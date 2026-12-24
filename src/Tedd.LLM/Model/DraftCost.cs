// Purpose: measure what the drafts of a draft model cost, so that speculative decoding can compare their cost with their use.
// Responsibilities: fit a line through the times of passes with different numbers of tokens, average the time of the draft model, and forget old values.
// Design intent: no pass serves the measurement only. The load of the computer and the length of the text change, thus the estimates follow them.
namespace Tedd.LLM.Model;

/// <summary>The cost of drafts, relative to the time of a pass with one token.</summary>
internal sealed class DraftCost
{
    private const double Rate = 1 / 64.0;     // Weight of the newest value
    private const double Prior = 0.1;         // With this variance of the number of tokens, the initial cost and the passes have the same weight.
    private const float InitialTokenCost = 0.1f, MinTokenCost = 0.01f, MaxTokenCost = 1f;

    private const float InitialStepCost = 0.02f, MaxStepCost = 1f;

    // Linear regression of the time of a pass on its number of tokens, with exponentially decreasing weights
    private double _tokens, _time, _variance, _covariance;

    /// <summary>The time that one more token adds to a pass.</summary>
    public float TokenCost { get; private set; } = InitialTokenCost;

    /// <summary>The time in which the draft model calculates one token.</summary>
    public float StepCost { get; private set; } = InitialStepCost;

    /// <summary>The time that one more draft needs in the draft model and in the pass.</summary>
    public float DraftTime => Fixed ?? TokenCost + StepCost;

    /// <summary>Use this value instead of the measured ones, so that the drafts of a test do not depend on time.</summary>
    internal float? Fixed { get; set; }

    /// <summary>Estimated time of a pass with one token, in the unit of the caller. 0 before the first pass.</summary>
    public double SingleTime { get; private set; }

    public void AddPass(int tokens, double time)
    {
        // The first passes can be slow, for example because the file was not in the memory. Then the cost seems to be so high that the drafts stop, and passes with one token
        // cannot correct it. Thus a pass that is much faster than the estimate starts the measurement again.
        if (_time == 0 || time < 0.6 * SingleTime * (1 + TokenCost * (tokens - 1)))
        {
            (_tokens, _time, _variance, _covariance) = (tokens, time, 0, 0);
        }
        else
        {
            // The limit is against interruptions by other processes.
            var (dn, dt) = (tokens - _tokens, Math.Min(time, 2 * SingleTime * (1 + TokenCost * (tokens - 1))) - _time);
            _tokens += Rate * dn;
            _time += Rate * dt;
            _variance = (1 - Rate) * (_variance + Rate * dn * dn);
            _covariance = (1 - Rate) * (_covariance + Rate * dn * dt);
        }
        // Without passes of different lengths, the variance decreases, and the cost goes back to its initial value.
        var more = _tokens - 1; // The average number of tokens after the first one
        var perToken = (_covariance + Prior * InitialTokenCost * _time) / (_variance + Prior * (1 + InitialTokenCost * more));
        var single = _time - perToken * more;
        TokenCost = single > 0 ? Math.Clamp((float)(perToken / single), MinTokenCost, MaxTokenCost) : MaxTokenCost;
        SingleTime = _time / (1 + TokenCost * more);
    }

    /// <summary>Call this for each pass, also if the draft model did not run before it.</summary>
    public void AddSteps(int steps, double time)
    {
        // Slow first steps, for example because the file was not in the memory, must not end the use of the draft model: without steps there are no new values.
        if (steps == 0) StepCost += (InitialStepCost - StepCost) / 256;
        else if (SingleTime > 0) StepCost += ((float)Math.Min(time / (steps * SingleTime), MaxStepCost) - StepCost) / 16;
    }
}
