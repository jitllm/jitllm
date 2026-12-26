package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/internal/localserver"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/sched"
)

// tagCmd is `jitllm tag <model.jlm|NAME> <text...>`: a token classifier's
// labelled spans of the text, one JSON object a text on stdout, each span by
// its bytes of the text's UTF-8. `jitllm redact` prints the text with the
// spans written as -form, or masked with -mask.
//
// With -lines, every line of stdin is read in turn.
func tagCmd(args []string, redact bool) error {
	name := "tag"
	if redact {
		name = "redact"
	}
	fs := flag.NewFlagSet(name, flag.ExitOnError)
	lines := fs.Bool("lines", false, "read every line of stdin instead of the text arguments")
	labels := fs.String("labels", "", "keep only these entities, comma-separated")
	ignore := fs.String("ignore", "O", "drop these entities, comma-separated")
	minScore := fs.Float64("min-score", 0, "drop a span whose score is below this")
	none := fs.Bool("none", false, "a span a token, not consecutive tokens of one entity")
	form := fs.String("form", "[{label}]", "what redact writes a span as, {label} its entity")
	mask := fs.String("mask", "", "one character redact writes each of a span's characters as, in place of -form")
	dev := fs.String("devices", deviceDefault("tag"), "where the blocks run, as run's -devices")
	layers := fs.Int("gpu-layers", -1, "cap the blocks offered to the device; -1 fits as many as the card holds")
	addr := fs.String("addr", localserver.DefaultAddr, "the jitllmd a model NAME is read through when one answers there")
	apiKey := fs.String("api-key", "", "the API key the jitllmd wants, if it has one (default: $JITLLM_API_KEY)")
	embedded := fs.Bool("embedded", false, "read in this process even when a jitllmd answers")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if err := misplacedFlag(fs); err != nil {
		return err
	}
	if fs.NArg() < 1 || (fs.NArg() < 2 && !*lines) {
		return fmt.Errorf("usage: jitllm %s [flags] <model.jlm|NAME> <text...>", name)
	}
	var maskRune rune
	if *mask != "" {
		r, n := utf8.DecodeRuneInString(*mask)
		if n != len(*mask) {
			return fmt.Errorf("-mask %q is not one character", *mask)
		}
		maskRune = r
	}
	texts := []string{strings.Join(fs.Args()[1:], " ")}
	if *lines {
		texts = texts[:0]
		sc := bufio.NewScanner(os.Stdin)
		sc.Buffer(make([]byte, 1<<20), 1<<26)
		for sc.Scan() {
			texts = append(texts, sc.Text())
		}
		if err := sc.Err(); err != nil {
			return err
		}
	}
	req := tagReq{Labels: splitList(*labels), Ignore: splitList(*ignore), MinScore: float32(*minScore), Form: *form, Mask: *mask}
	if req.Ignore == nil {
		req.Ignore = []string{}
	}
	if *none {
		req.Aggregation = "none"
	}
	remote := map[string]bool{"lines": true, "addr": true, "api-key": true, "embedded": true,
		"labels": true, "ignore": true, "min-score": true, "none": true, "form": true, "mask": true}
	svc, path, err := runTarget(context.Background(), fs.Arg(0), *addr, keyOf(*apiKey), *embedded, engineFlags(fs, remote), os.Stderr)
	if err != nil {
		return err
	}
	out := bufio.NewWriter(os.Stdout)
	defer out.Flush()
	if svc != nil {
		return tagRemote(svc.Addr, keyOf(*apiKey), fs.Arg(0), redact, req, texts, out)
	}
	t0 := time.Now()
	mo, iopts := loadOpts(nil, 0)
	m, err := model.Open(path, mo...)
	if err != nil {
		return err
	}
	defer m.Close()
	if len(m.Cfg.Labels) == 0 {
		return fmt.Errorf("%s is not a token classifier: its container states no labels", fs.Arg(0))
	}
	if m.Vocab == nil {
		return fmt.Errorf("%s: no tokenizer: %v", fs.Arg(0), m.TokErr)
	}
	tg, err := engine.NewTagger(m, iopts...)
	if err != nil {
		return err
	}
	defer tg.Close()
	g, closeDev, devName, err := openDevices(*dev, sched.Mem{}, 0, m.StreamGroups(), 0)
	if err != nil {
		return err
	}
	defer closeDev()
	if g != nil {
		if err := tg.SetDeviceLayers(g, *layers); err != nil {
			return err
		}
		defer tg.SetDeviceLayers(nil, 0)
	}
	fmt.Fprintf(os.Stderr, "%s: %d labels, %d blocks on %s, loaded in %v\n",
		fs.Arg(0), len(m.Cfg.Labels), tg.DeviceBlocks(), devName, time.Since(t0).Round(time.Millisecond))
	opts := []engine.TagOption{engine.WithIgnoreLabels(req.Ignore...), engine.WithMinScore(req.MinScore), engine.WithRedactForm(*form)}
	if len(req.Labels) != 0 {
		opts = append(opts, engine.WithLabels(req.Labels...))
	}
	if *none {
		opts = append(opts, engine.WithAggregation(engine.AggNone))
	}
	if maskRune != 0 {
		opts = append(opts, engine.WithRedactMask(maskRune))
	}
	for _, text := range texts {
		t := time.Now()
		spans, err := tg.Tag(text, opts...)
		if err != nil {
			return err
		}
		res := tagLine{Spans: make([]tagLineSpan, len(spans))}
		for i, s := range spans {
			res.Spans[i] = tagLineSpan{Start: s.Start, End: s.End, Label: s.Label, Score: s.Score, Text: text[s.Start:s.End]}
		}
		if redact {
			r := engine.RedactSpans(text, spans, opts...)
			res.Redacted = &r
		}
		fmt.Fprintf(os.Stderr, "%d spans in %v\n", len(spans), time.Since(t).Round(time.Microsecond))
		if err := writeTagLine(out, redact, res); err != nil {
			return err
		}
	}
	return nil
}

type tagReq struct {
	Labels      []string `json:"labels,omitempty"`
	Ignore      []string `json:"ignore_labels"`
	MinScore    float32  `json:"min_score,omitempty"`
	Aggregation string   `json:"aggregation,omitempty"`
	Form        string   `json:"form,omitempty"`
	Mask        string   `json:"mask,omitempty"`
}

type tagLineSpan struct {
	Start int     `json:"start"`
	End   int     `json:"end"`
	Label string  `json:"label"`
	Score float32 `json:"score"`
	Text  string  `json:"text"`
}

type tagLine struct {
	Spans    []tagLineSpan `json:"spans"`
	Redacted *string       `json:"redacted,omitempty"`
}

// writeTagLine prints a text's answer: its spans as JSON, or redact's text.
func writeTagLine(out io.Writer, redact bool, res tagLine) error {
	if redact {
		_, err := fmt.Fprintln(out, *res.Redacted)
		return err
	}
	b, err := json.Marshal(res)
	if err != nil {
		return err
	}
	_, err = fmt.Fprintf(out, "%s\n", b)
	return err
}

func splitList(s string) []string {
	var out []string
	for _, x := range strings.Split(s, ",") {
		if x = strings.TrimSpace(x); x != "" {
			out = append(out, x)
		}
	}
	return out
}

// tagRemote reads texts through the jitllmd at addr: /v1/redact or /v1/tag.
func tagRemote(addr, key, model string, redact bool, q tagReq, texts []string, out io.Writer) error {
	route := "/v1/tag"
	if redact {
		route = "/v1/redact"
	}
	c := localserver.NewClient()
	defer c.CloseIdleConnections()
	for _, t := range texts {
		body := tagRemoteRow{model, t, q}
		b, err := json.Marshal(body)
		if err != nil {
			return err
		}
		req, err := http.NewRequest(http.MethodPost, localserver.BaseURL(addr)+route, bytes.NewReader(b))
		if err != nil {
			return err
		}
		req.Header.Set("Content-Type", "application/json")
		localserver.Authorize(req, key)
		resp, err := c.Do(req)
		if err != nil {
			return err
		}
		var r tagRemoteR
		err = json.NewDecoder(resp.Body).Decode(&r)
		resp.Body.Close()
		switch {
		case err != nil:
			return fmt.Errorf("the service's answer: %w", err)
		case r.Error != nil:
			return fmt.Errorf("the service: %s", r.Error.Message)
		case len(r.Data) != 1:
			return fmt.Errorf("the service returned %d answers for one text", len(r.Data))
		}
		if err := writeTagLine(out, redact, r.Data[0]); err != nil {
			return err
		}
	}
	return nil
}

type tagRemoteR struct {
	Data  []tagLine       `json:"data"`
	Error *tagRemoteError `json:"error"`
}

type tagRemoteError struct {
	Message string `json:"message"`
}

type tagRemoteRow struct {
	Model string `json:"model"`
	Input string `json:"input"`
	tagReq
}
