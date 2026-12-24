// Purpose: make the sketch of the output matrix while the model decodes.
// Responsibilities: collect hidden states, build the sketch on a background thread, and release it before the weights.
// Design intent: the statistics come from the first tokens that the model really decodes, thus the start of a model needs no additional pass and no additional time.
using Tedd.LLM.Gguf;

namespace Tedd.LLM.Kernels;

internal sealed unsafe class OutputSketchSource : IDisposable
{
    private readonly GgufTensorInfo _weight;
    private readonly int _columns;
    private readonly object _gate = new();
    private readonly CancellationTokenSource _cancel = new();
    private readonly HashSet<int> _tokens = [];
    private float[] _states;
    private volatile bool _complete;
    private volatile OutputSketch _sketch;
    private Thread _builder;

    public OutputSketchSource(GgufTensorInfo weight)
    {
        _weight = weight;
        _columns = checked((int)weight.Ne0);
        _states = new float[OutputSketch.StateCount * _columns];
    }

    /// <summary>The sketch, or null as long as it does not exist.</summary>
    public OutputSketch Sketch => _sketch;

    /// <summary>True if <see cref="Add"/> does not need more states.</summary>
    public bool IsComplete => _complete;

    /// <summary>For tests: starts the thread of the build.</summary>
    internal Action<Thread> StartThread { get; init; } = static thread => thread.Start();

    /// <summary>Number of the states that <see cref="Add"/> has collected.</summary>
    internal int Count { get { lock (_gate) return _tokens.Count; } }

    /// <summary>
    /// Add the hidden state after <paramref name="token"/>, if more states are necessary. Each token counts once, because a text that repeats itself gives no useful
    /// statistics. After the last state, the build starts.
    /// </summary>
    public void Add(int token, float* state)
    {
        if (_complete) return;
        lock (_gate)
        {
            if (_complete || !_tokens.Add(token)) return;
            new ReadOnlySpan<float>(state, _columns).CopyTo(_states.AsSpan((_tokens.Count - 1) * _columns));
            if (_tokens.Count < OutputSketch.StateCount) return;
            _complete = true;
            var builder = new Thread(Build) { IsBackground = true, Name = "Tedd.LLM.OutputSketch" };
            try
            {
                StartThread(builder);
                _builder = builder;
            }
            catch (Exception e) when (e is OutOfMemoryException or ThreadStartException)
            {
                _states = null; // The complete matrix gives the same logits.
            }
        }
    }

    private void Build()
    {
        try { _sketch = OutputSketch.TryBuild(_weight, _states, _cancel.Token); }
        catch (Exception) { /* The complete matrix gives the same logits. */ }
        _states = null;
    }

    /// <summary>Wait until a started build has ended.</summary>
    internal void WaitForBuild()
    {
        Thread builder;
        lock (_gate) builder = _builder;
        builder?.Join();
    }

    public void Dispose()
    {
        lock (_gate) _complete = true;
        _cancel.Cancel();
        WaitForBuild();
        _sketch?.Dispose();
        _sketch = null;
        _cancel.Dispose();
    }
}
