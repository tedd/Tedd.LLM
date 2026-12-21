// Purpose: streaming stop-sequence / reverse-prompt detector with exact holdback buffering.
// Responsibilities: guarantee stop sequences spanning multiple token pieces are detected cleanly and never leaked to stdout or HTTP streams.
namespace Tedd.LLM.Cli.Templates;

public sealed class StopSequenceDetector
{
    private readonly string[] _stops;
    private readonly int _maxStopLen;
    private string _buffer = string.Empty;

    public bool IsStopped { get; private set; }
    public string MatchedStop { get; private set; }

    public StopSequenceDetector(IEnumerable<string> stopSequences)
    {
        _stops = stopSequences?
            .Where(static s => !string.IsNullOrEmpty(s))
            .Distinct(StringComparer.Ordinal)
            .ToArray() ?? [];

        foreach (var s in _stops)
            if (s.Length > _maxStopLen) _maxStopLen = s.Length;
    }

    /// <summary>Feed newly decoded text and return the portion guaranteed safe to emit immediately.</summary>
    public string Push(string text)
    {
        if (IsStopped || string.IsNullOrEmpty(text))
            return string.Empty;

        if (_stops.Length == 0)
            return text;

        _buffer += text;

        // Check for the earliest full stop match in the buffer.
        var bestIdx = -1;
        string bestStop = null;
        for (var i = 0; i < _stops.Length; i++)
        {
            var idx = _buffer.IndexOf(_stops[i], StringComparison.Ordinal);
            if (idx >= 0 && (bestIdx < 0 || idx < bestIdx))
            {
                bestIdx = idx;
                bestStop = _stops[i];
            }
        }

        if (bestIdx >= 0)
        {
            IsStopped = true;
            MatchedStop = bestStop;
            var safe = _buffer[..bestIdx];
            _buffer = string.Empty;
            return safe;
        }

        // Compute the longest suffix of _buffer that is a strict prefix of any stop sequence.
        var holdback = 0;
        var maxCheck = Math.Min(_buffer.Length, _maxStopLen - 1);
        for (var len = maxCheck; len >= 1; len--)
        {
            var suffix = _buffer.AsSpan(_buffer.Length - len, len);
            for (var i = 0; i < _stops.Length; i++)
            {
                var stop = _stops[i];
                if (stop.Length > len && stop.AsSpan(0, len).SequenceEqual(suffix))
                {
                    holdback = len;
                    break;
                }
            }
            if (holdback > 0) break;
        }

        if (holdback == 0)
        {
            var emit = _buffer;
            _buffer = string.Empty;
            return emit;
        }

        var emitLen = _buffer.Length - holdback;
        if (emitLen <= 0)
            return string.Empty;

        var emitted = _buffer[..emitLen];
        _buffer = _buffer[emitLen..];
        return emitted;
    }

    /// <summary>Flush any held-back characters once generation ends without hitting a stop sequence.</summary>
    public string Flush()
    {
        if (IsStopped || _buffer.Length == 0)
        {
            _buffer = string.Empty;
            return string.Empty;
        }
        var rest = _buffer;
        _buffer = string.Empty;
        return rest;
    }
}
