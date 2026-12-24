// Purpose: measure what drafts cost, so that speculative decoding can compare their cost with their use.
// Responsibilities: fit a line through the times of passes with different numbers of tokens, average the time of the draft model, and forget old values.
// Design intent: no pass serves the measurement only. The load of the computer and the length of the text change, thus the estimates follow them.
namespace Tedd.LLM.Model;

/// <summary>The cost of drafts, relative to the time of a pass with one token.</summary>
/// <param name="threads">Threads of a pass. With more threads, a pass waits longer for the weights, thus one more token costs less.</param>
/// <param name="initialStepCost">The expected value of <see cref="StepCost"/>.</param>
internal sealed class DraftCost(int threads, float initialStepCost = DraftCost.SmallStepCost)
{
    /// <summary>The time of a step in a draft model that is a small part of the large model.</summary>
    public const float SmallStepCost = 0.02f;

    private const int MaxPasses = 64;         // The newest pass has the weight 1/64, and more after the start of the measurement.
    private const double Prior = 0.1;         // With this variance of the number of tokens, the initial cost and the passes have the same weight.
    private const float MinTokenCost = 0.01f, MaxTokenCost = 1f;

    private const float MaxStepCost = 1f;

    // Measured: 0.65-0.9 with 1 thread, 0.2-0.45 with 4, 0.12-0.28 with 8, and 0.08-0.13 with 16.
    private readonly float _initialTokenCost = GetInitialTokenCost(threads);

    // Linear regression of the time of a pass on its number of tokens, with exponentially decreasing weights
    private double _tokens, _time, _variance, _covariance;
    private int _passes;

    /// <summary>The time that one more token adds to a pass.</summary>
    public float TokenCost { get; private set; } = GetInitialTokenCost(threads);

    /// <summary>The time in which the draft model calculates one token.</summary>
    public float StepCost { get; private set; } = initialStepCost;

    /// <summary>The time that one more draft needs in the pass, if it is known without a draft model.</summary>
    public float LookupTime => Fixed ?? TokenCost;

    /// <summary>The time that one more draft needs in the draft model and in the pass.</summary>
    public float DraftTime => Fixed ?? TokenCost + StepCost;

    // A draft is useful while its probability is greater than its cost multiplied by the number of tokens that the decoder gets in the time of a pass with one token. This number
    // depends on the cost: with recorded drafts of Qwen3.5-0.8B, about 2 was good for 16 threads and 1.2 for 2 threads. The speed changes only a little with it.
    private float TokenRate => 1f + 1.2f * MathF.Pow(1f - MathF.Min(1f, DraftTime), 2);
    private const float NextDraft = 0.85f; // The usual probability of a draft if the one before it is right

    /// <summary>A draft that a draft model has calculated is useful in the pass if its probability is not less than this value.</summary>
    public float UseLimit => TokenRate * LookupTime;

    /// <summary>The calculation of one more draft is useful if the probability of the last one is not less than this value.</summary>
    public float StepLimit => TokenRate / NextDraft * DraftTime;

    /// <summary>Use this value instead of the measured ones, so that the drafts of a test do not depend on time.</summary>
    internal float? Fixed { get; set; }

    /// <summary>Estimated time of a pass with one token, in the unit of the caller. 0 before the first pass.</summary>
    public double SingleTime { get; private set; }

    private static float GetInitialTokenCost(int threads) => 0.75f / MathF.Pow(threads, 0.7f);

    public void AddPass(int tokens, double time)
    {
        // The first passes can be slow, for example because the file was not in the memory. Then the cost of a token seems to be much too high or too low. If it is so high that
        // the drafts stop, passes with one token cannot correct it. Thus a pass that is faster than the estimate starts the measurement again.
        if (_time == 0 || time < 0.75 * SingleTime * (1 + TokenCost * (tokens - 1)))
        {
            (_passes, _tokens, _time, _variance, _covariance) = (1, tokens, time, 0, 0);
        }
        else
        {
            _passes = Math.Min(_passes + 1, MaxPasses);
            var rate = 1.0 / _passes;
            // The limit is against interruptions by other processes.
            var (dn, dt) = (tokens - _tokens, Math.Min(time, 2 * SingleTime * (1 + TokenCost * (tokens - 1))) - _time);
            _tokens += rate * dn;
            _time += rate * dt;
            _variance = (1 - rate) * (_variance + rate * dn * dn);
            _covariance = (1 - rate) * (_covariance + rate * dn * dt);
        }
        // Without passes of different lengths, the variance decreases, and the cost goes back to its initial value.
        var more = _tokens - 1; // The average number of tokens after the first one
        var perToken = (_covariance + Prior * _initialTokenCost * _time) / (_variance + Prior * (1 + _initialTokenCost * more));
        var single = _time - perToken * more;
        TokenCost = single > 0 ? Math.Clamp((float)(perToken / single), MinTokenCost, MaxTokenCost) : MaxTokenCost;
        SingleTime = _time / (1 + TokenCost * more);
    }

    /// <summary>
    /// Call this for a pass whose time is not a measure, so that an estimate that is too high for any draft does not stay. Without a measured pass, the initial cost stays.
    /// </summary>
    public void AddPassWithoutTime()
    {
        if (_time > 0) AddPass(1, SingleTime);
    }

    /// <summary>Call this for each pass, also if the draft model did not run before it.</summary>
    public void AddSteps(int steps, double time)
    {
        // Slow first steps, for example because the file was not in the memory, must not end the use of the draft model: without steps there are no new values.
        if (steps == 0) StepCost += (initialStepCost - StepCost) / 256;
        else if (SingleTime > 0) StepCost += ((float)Math.Min(time / (steps * SingleTime), MaxStepCost) - StepCost) / 16;
    }
}
