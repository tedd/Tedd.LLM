// Purpose: Ollama-compatible Modelfile parser supporting FROM, SYSTEM, TEMPLATE, PARAMETER, MESSAGE, LICENSE, and ADAPTER directives.
// Responsibilities: parse single-line and triple-quoted multiline blocks accurately for `create` CLI and `/api/create` HTTP API.
using System.Globalization;
using System.Text;
using Tedd.LLM.Cli.Sampling;
using Tedd.LLM.Cli.Templates;

namespace Tedd.LLM.Cli.Models;

public sealed class ParsedModelfile
{
    public string From { get; set; }
    public string System { get; set; }
    public string Template { get; set; }
    public string License { get; set; }
    public string Adapter { get; set; }
    public Dictionary<string, List<string>> Parameters { get; } = new(StringComparer.OrdinalIgnoreCase);
    public List<ChatMessage> Messages { get; } = [];
    public string RawText { get; set; } = string.Empty;

    public void AddParameter(string key, string value)
    {
        if (!Parameters.TryGetValue(key, out var list))
        {
            list = [];
            Parameters[key] = list;
        }
        list.Add(value);
    }

    /// <summary>Set the sampling values of a stored model. Its other parameters, such as num_ctx, have no effect here.</summary>
    public static void ApplySampling(Dictionary<string, List<string>> parameters, SamplingParams sampling)
    {
        var modelfile = new ParsedModelfile();
        foreach (var (key, values) in parameters)
            foreach (var value in values) modelfile.AddParameter(key, value);
        int? numCtx = null, numGpu = null, numThread = null, numBatch = null;
        modelfile.ApplyParametersTo(sampling, ref numCtx, ref numGpu, ref numThread, ref numBatch);
    }

    public void ApplyParametersTo(SamplingParams sampling, ref int? numCtx, ref int? numGpu, ref int? numThread, ref int? numBatch)
    {
        foreach (var (key, values) in Parameters)
        {
            if (values.Count == 0) continue;
            var last = values[^1];
            switch (key.ToLowerInvariant())
            {
                case "temperature":
                    if (float.TryParse(last, NumberStyles.Float, CultureInfo.InvariantCulture, out var temp)) sampling.Temperature = temp;
                    break;
                case "top_k":
                    if (int.TryParse(last, NumberStyles.Integer, CultureInfo.InvariantCulture, out var topK)) sampling.TopK = topK;
                    break;
                case "top_p":
                    if (float.TryParse(last, NumberStyles.Float, CultureInfo.InvariantCulture, out var topP)) sampling.TopP = topP;
                    break;
                case "min_p":
                    if (float.TryParse(last, NumberStyles.Float, CultureInfo.InvariantCulture, out var minP)) sampling.MinP = minP;
                    break;
                case "typical_p":
                    if (float.TryParse(last, NumberStyles.Float, CultureInfo.InvariantCulture, out var typP)) sampling.TypicalP = typP;
                    break;
                case "repeat_penalty":
                    if (float.TryParse(last, NumberStyles.Float, CultureInfo.InvariantCulture, out var rp)) sampling.RepeatPenalty = rp;
                    break;
                case "repeat_last_n":
                    if (int.TryParse(last, NumberStyles.Integer, CultureInfo.InvariantCulture, out var rln)) sampling.RepeatLastN = rln;
                    break;
                case "presence_penalty":
                    if (float.TryParse(last, NumberStyles.Float, CultureInfo.InvariantCulture, out var pp)) sampling.PresencePenalty = pp;
                    break;
                case "frequency_penalty":
                    if (float.TryParse(last, NumberStyles.Float, CultureInfo.InvariantCulture, out var fp)) sampling.FrequencyPenalty = fp;
                    break;
                case "mirostat":
                    if (int.TryParse(last, NumberStyles.Integer, CultureInfo.InvariantCulture, out var mir)) sampling.Mirostat = mir;
                    break;
                case "mirostat_tau":
                    if (float.TryParse(last, NumberStyles.Float, CultureInfo.InvariantCulture, out var tau)) sampling.MirostatTau = tau;
                    break;
                case "mirostat_eta":
                    if (float.TryParse(last, NumberStyles.Float, CultureInfo.InvariantCulture, out var eta)) sampling.MirostatEta = eta;
                    break;
                case "seed":
                    if (long.TryParse(last, NumberStyles.Integer, CultureInfo.InvariantCulture, out var seed)) sampling.Seed = seed;
                    break;
                case "num_predict":
                    if (int.TryParse(last, NumberStyles.Integer, CultureInfo.InvariantCulture, out var np)) sampling.MaxTokens = np;
                    break;
                case "num_ctx":
                    if (int.TryParse(last, NumberStyles.Integer, CultureInfo.InvariantCulture, out var nc)) numCtx = nc;
                    break;
                case "num_gpu":
                    if (int.TryParse(last, NumberStyles.Integer, CultureInfo.InvariantCulture, out var ng)) numGpu = ng;
                    break;
                case "num_thread":
                    if (int.TryParse(last, NumberStyles.Integer, CultureInfo.InvariantCulture, out var nt)) numThread = nt;
                    break;
                case "num_batch":
                    if (int.TryParse(last, NumberStyles.Integer, CultureInfo.InvariantCulture, out var nb)) numBatch = nb;
                    break;
                case "stop":
                    foreach (var s in values)
                        if (!string.IsNullOrEmpty(s)) sampling.StopSequences.Add(s);
                    break;
            }
        }
    }
}

public static class ModelfileParser
{
    public static ParsedModelfile Parse(string content)
    {
        var result = new ParsedModelfile { RawText = content ?? string.Empty };
        if (string.IsNullOrWhiteSpace(content))
            return result;

        var pos = 0;
        var len = content.Length;

        while (pos < len)
        {
            SkipBlankAndComments(content, ref pos);
            if (pos >= len) break;

            var directive = ReadWord(content, ref pos).ToUpperInvariant();
            SkipSpaces(content, ref pos);

            switch (directive)
            {
                case "FROM":
                    result.From = UnquoteSingleLine(ReadRestOfLine(content, ref pos));
                    break;
                case "ADAPTER":
                    result.Adapter = UnquoteSingleLine(ReadRestOfLine(content, ref pos));
                    break;
                case "SYSTEM":
                    result.System = ReadValue(content, ref pos);
                    break;
                case "TEMPLATE":
                    result.Template = ReadValue(content, ref pos);
                    break;
                case "LICENSE":
                    var lic = ReadValue(content, ref pos);
                    result.License = string.IsNullOrEmpty(result.License) ? lic : result.License + "\n\n" + lic;
                    break;
                case "PARAMETER":
                {
                    var key = ReadWord(content, ref pos);
                    SkipSpaces(content, ref pos);
                    var val = ReadValue(content, ref pos);
                    if (!string.IsNullOrEmpty(key))
                        result.AddParameter(key, val);
                    break;
                }
                case "MESSAGE":
                {
                    var role = ReadWord(content, ref pos);
                    SkipSpaces(content, ref pos);
                    var msg = ReadValue(content, ref pos);
                    if (!string.IsNullOrEmpty(role))
                        result.Messages.Add(new ChatMessage(role, msg));
                    break;
                }
                default:
                    // Skip unknown directive line gracefully.
                    ReadRestOfLine(content, ref pos);
                    break;
            }
        }

        return result;
    }

    private static void SkipBlankAndComments(string s, ref int pos)
    {
        while (pos < s.Length)
        {
            var c = s[pos];
            if (c is ' ' or '\t' or '\r' or '\n') { pos++; continue; }
            if (c == '#')
            {
                while (pos < s.Length && s[pos] != '\n') pos++;
                continue;
            }
            break;
        }
    }

    private static void SkipSpaces(string s, ref int pos)
    {
        while (pos < s.Length && s[pos] is ' ' or '\t') pos++;
    }

    private static string ReadWord(string s, ref int pos)
    {
        var start = pos;
        while (pos < s.Length && s[pos] is not (' ' or '\t' or '\r' or '\n')) pos++;
        return s[start..pos];
    }

    private static string ReadRestOfLine(string s, ref int pos)
    {
        var start = pos;
        while (pos < s.Length && s[pos] is not ('\r' or '\n')) pos++;
        var line = s[start..pos].Trim();
        if (pos < s.Length && s[pos] == '\r') pos++;
        if (pos < s.Length && s[pos] == '\n') pos++;
        return line;
    }

    private static string ReadValue(string s, ref int pos)
    {
        if (pos + 2 < s.Length && s[pos] == '"' && s[pos + 1] == '"' && s[pos + 2] == '"')
        {
            pos += 3;
            var start = pos;
            var endIdx = s.IndexOf("\"\"\"", pos, StringComparison.Ordinal);
            if (endIdx < 0)
            {
                pos = s.Length;
                return s[start..];
            }
            var inner = s[start..endIdx];
            pos = endIdx + 3;
            // Consume remainder of line.
            while (pos < s.Length && s[pos] != '\n') pos++;
            if (pos < s.Length && s[pos] == '\n') pos++;
            return inner;
        }

        var line = ReadRestOfLine(s, ref pos);
        return UnquoteSingleLine(line);
    }

    private static string UnquoteSingleLine(string value)
    {
        if (value.Length >= 2 && ((value[0] == '"' && value[^1] == '"') || (value[0] == '\'' && value[^1] == '\'')))
        {
            var inner = value[1..^1];
            if (value[0] == '"')
            {
                var sb = new StringBuilder(inner.Length);
                for (var i = 0; i < inner.Length; i++)
                {
                    if (inner[i] == '\\' && i + 1 < inner.Length)
                    {
                        i++;
                        sb.Append(inner[i] switch
                        {
                            'n' => '\n',
                            'r' => '\r',
                            't' => '\t',
                            '"' => '"',
                            '\\' => '\\',
                            var other => other
                        });
                    }
                    else
                    {
                        sb.Append(inner[i]);
                    }
                }
                return sb.ToString();
            }
            return inner;
        }
        return value;
    }
}
