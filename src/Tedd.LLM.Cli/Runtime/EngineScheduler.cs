// Purpose: share one LlmEngine between several generations.
// Responsibilities: give the engine to one operation at a time, and run the next tokens of all decoding generations as one lockstep batch.
// Design intent: a batch reads the weights from memory once for all sequences, thus N generations together are much faster than N in turn. There is no scheduler
// thread: the caller that completes a batch runs it. A single generation has no thread switch and no waiting.
using Tedd.LLM.Model;

namespace Tedd.LLM.Cli.Runtime;

internal sealed class EngineScheduler : IDisposable
{
    /// <summary>
    /// Waiting time for generations that have not chosen their next token yet. Sampling needs less than 2 ms, thus only a generation with a slow client is late. The others
    /// do not wait for it again until it returns.
    /// </summary>
    private const int LateMilliseconds = 10;

    /// <summary>A generation in its decode phase. Dispose it at the end of this phase, so that the other generations do not wait for it.</summary>
    public sealed class Decoder(EngineScheduler scheduler, LlmSequenceState sequence) : IDisposable
    {
        public readonly LlmSequenceState Sequence = sequence;
        internal int Token;
        internal float[] Logits;
        internal LogitSelection Selection;
        internal bool Expected; // The next batch waits for this decoder.
        internal TaskCompletionSource<Decoder[]> Turn; // Result: the batch that this decoder must run, or null when another decoder has run it.

        public void Dispose() => scheduler.Leave(this);
    }

    private readonly LlmEngine _engine;
    private readonly object _gate = new();
    private readonly Queue<TaskCompletionSource> _exclusive = new();
    private readonly List<Decoder> _decoders = [];
    private readonly List<Decoder> _ready = [];
    private readonly Timer _late;
    private bool _busy, _lastWasBatch;
    private int _expected;

    public EngineScheduler(LlmEngine engine)
    {
        _engine = engine;
        _late = new Timer(static s => ((EngineScheduler)s).StopWaiting(), this, Timeout.Infinite, Timeout.Infinite);
    }

    /// <summary>Generations in their decode phase.</summary>
    public int DecoderCount { get { lock (_gate) return _decoders.Count; } }

    /// <summary>Lockstep batches with more than one sequence, for tests.</summary>
    internal long SharedBatches { get; private set; }

    /// <summary>Run <paramref name="work"/> while no other operation uses the engine. A long prefill must call this for each chunk, so that other generations can continue.</summary>
    public async Task RunAsync(Action work)
    {
        TaskCompletionSource turn = null;
        lock (_gate)
        {
            if (_busy || _exclusive.Count > 0 || _ready.Count > 0)
                _exclusive.Enqueue(turn = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously));
            else _busy = true;
            if (turn != null && !_busy) StartNext();
        }
        if (turn != null) await turn.Task;
        try { work(); }
        finally { Release(wasBatch: false); }
    }

    /// <summary>Start the decode phase of <paramref name="sequence"/>.</summary>
    public Decoder Join(LlmSequenceState sequence)
    {
        var decoder = new Decoder(this, sequence) { Expected = true };
        lock (_gate)
        {
            _decoders.Add(decoder);
            _expected++;
        }
        return decoder;
    }

    private void Leave(Decoder decoder)
    {
        lock (_gate)
        {
            if (!_decoders.Remove(decoder)) return;
            if (decoder.Expected) { decoder.Expected = false; _expected--; }
            if (!_busy) StartNext();
        }
    }

    /// <summary>
    /// Append <paramref name="token"/> and calculate the next logits, together with the other decoding generations. Logits that are not in the
    /// <paramref name="selection"/> are not useful.
    /// </summary>
    public Task DecodeAsync(Decoder decoder, int token, float[] logits, LogitSelection selection = default)
    {
        decoder.Token = token;
        decoder.Logits = logits;
        decoder.Selection = selection;
        return DecodeAsync(decoder);
    }

    private async Task DecodeAsync(Decoder decoder)
    {
        Decoder[] batch = null;
        lock (_gate)
        {
            if (decoder.Expected) { decoder.Expected = false; _expected--; }
            _ready.Add(decoder);
            if (!_busy && _expected == 0 && !(_lastWasBatch && _exclusive.Count > 0)) batch = TakeBatch();
            else
            {
                decoder.Turn = new TaskCompletionSource<Decoder[]>(TaskCreationOptions.RunContinuationsAsynchronously);
                if (!_busy) StartNext();
            }
        }
        batch ??= await decoder.Turn.Task;
        if (batch != null) RunBatch(decoder, batch);
    }

    // The callers of the following two methods hold _gate and have seen that the engine is free.

    private Decoder[] TakeBatch()
    {
        _busy = true;
        var batch = _ready.ToArray();
        _ready.Clear();
        return batch;
    }

    private void StartNext()
    {
        // Batches and other operations alternate, so that a prefill does not stop the output of the other generations, and the reverse.
        if (_exclusive.Count > 0 && (_lastWasBatch || _ready.Count == 0))
        {
            _busy = true;
            _exclusive.Dequeue().SetResult();
        }
        else if (_ready.Count > 0)
        {
            if (_expected == 0)
            {
                var batch = TakeBatch();
                batch[0].Turn.SetResult(batch);
            }
            else _late.Change(LateMilliseconds, Timeout.Infinite);
        }
    }

    private void StopWaiting()
    {
        lock (_gate)
        {
            if (_busy || _ready.Count == 0 || _expected == 0) return;
            foreach (var decoder in _decoders) decoder.Expected = false;
            _expected = 0;
            StartNext();
        }
    }

    private void RunBatch(Decoder self, Decoder[] batch)
    {
        Exception error = null;
        try
        {
            if (batch.Length == 1) _engine.ForwardTokensSelectedLogits(self.Sequence, [self.Token], self.Logits, self.Selection);
            else
            {
                SharedBatches++;
                _engine.ForwardBatchSingleToken(Array.ConvertAll(batch, d => d.Sequence), Array.ConvertAll(batch, d => d.Token), Array.ConvertAll(batch, d => d.Logits),
                    Array.ConvertAll(batch, d => d.Selection));
            }
        }
        catch (Exception e) { error = e; }

        lock (_gate)
        {
            foreach (var decoder in batch)
            {
                if (_decoders.Contains(decoder)) { decoder.Expected = true; _expected++; }
                if (decoder == self) continue;
                if (error == null) decoder.Turn.SetResult(null);
                else decoder.Turn.SetException(new InvalidOperationException("The shared decode step failed: " + error.Message, error));
            }
        }
        Release(wasBatch: true);
        if (error != null) throw new InvalidOperationException("The decode step failed: " + error.Message, error);
    }

    private void Release(bool wasBatch)
    {
        lock (_gate)
        {
            _busy = false;
            _lastWasBatch = wasBatch;
            StartNext();
        }
    }

    public void Dispose() => _late.Dispose();
}
