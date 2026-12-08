package server

import (
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"unicode/utf8"
)

// POST /v1/tag and /v1/redact: a token classifier's labelled spans of each
// input, and each input with them redacted. An adapter like the rest of the
// shim: it builds TagOptions and calls Backend.Tag.

// tagRequest is either route's request. input is a string or an array of
// strings; aggregation is "simple" (the default) or "none".
type tagRequest struct {
	Model        string          `json:"model"`
	Input        json.RawMessage `json:"input"`
	Labels       []string        `json:"labels"`
	IgnoreLabels []string        `json:"ignore_labels"`
	MinScore     float32         `json:"min_score"`
	Aggregation  string          `json:"aggregation"`
	// Form and Mask are /v1/redact's: what a span is written as ({label}
	// its entity), or the character each of its characters is written as.
	Form string `json:"form"`
	Mask string `json:"mask"`
}

// tagSpan is a span by its bytes of the input's UTF-8, with its text.
type tagSpan struct {
	Start int     `json:"start"`
	End   int     `json:"end"`
	Label string  `json:"label"`
	Score float32 `json:"score"`
	Text  string  `json:"text"`
}

type tagData struct {
	Index    int       `json:"index"`
	Spans    []tagSpan `json:"spans"`
	Redacted *string   `json:"redacted,omitempty"`
}

type tagResponse struct {
	Object string    `json:"object"`
	Model  string    `json:"model"`
	Data   []tagData `json:"data"`
}

func tagInputs(raw json.RawMessage) ([]string, error) {
	var s string
	if json.Unmarshal(raw, &s) == nil {
		if s == "" {
			return nil, errors.New("input cannot be an empty string")
		}
		return []string{s}, nil
	}
	var texts []string
	if json.Unmarshal(raw, &texts) == nil && len(texts) > 0 {
		return texts, nil
	}
	return nil, errors.New("input must be a string or a non-empty array of strings")
}

func (c *compat) tag(w http.ResponseWriter, r *http.Request)    { c.tagOrRedact(w, r, false) }
func (c *compat) redact(w http.ResponseWriter, r *http.Request) { c.tagOrRedact(w, r, true) }

func (c *compat) tagOrRedact(w http.ResponseWriter, r *http.Request, redact bool) {
	if r.Method != http.MethodPost {
		oaFail(w, http.StatusMethodNotAllowed, "POST only", "invalid_request_error")
		return
	}
	var req tagRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		oaFail(w, http.StatusBadRequest, err.Error(), "invalid_request_error")
		return
	}
	inputs, err := tagInputs(req.Input)
	if err != nil {
		oaFail(w, http.StatusBadRequest, err.Error(), "invalid_request_error")
		return
	}
	o := TagOptions{Model: req.Model, Inputs: inputs, Labels: req.Labels, Ignore: req.IgnoreLabels,
		MinScore: req.MinScore, Redact: redact, Form: req.Form}
	switch req.Aggregation {
	case "", "simple":
	case "none":
		o.None = true
	default:
		oaFail(w, http.StatusBadRequest, fmt.Sprintf("aggregation %q is not one of \"simple\", \"none\"", req.Aggregation), "invalid_request_error")
		return
	}
	if req.Mask != "" {
		m, n := utf8.DecodeRuneInString(req.Mask)
		if n != len(req.Mask) || m == utf8.RuneError {
			oaFail(w, http.StatusBadRequest, "mask must be one character", "invalid_request_error")
			return
		}
		o.Mask = m
	}
	res, err := c.b.Tag(r.Context(), o)
	if err != nil {
		oaFailErr(w, err)
		return
	}
	out := tagResponse{Object: "list", Model: res.ModelID, Data: make([]tagData, len(inputs))}
	for i, spans := range res.Spans {
		d := tagData{Index: i, Spans: make([]tagSpan, len(spans))}
		for k, s := range spans {
			d.Spans[k] = tagSpan{Start: s.Start, End: s.End, Label: s.Label, Score: s.Score, Text: inputs[i][s.Start:s.End]}
		}
		if redact {
			d.Redacted = &res.Redacted[i]
		}
		out.Data[i] = d
	}
	writeJSON(w, http.StatusOK, out)
}

// tagFields is the capability manifest's description of a tag request's
// fields, and with redact of /v1/redact's.
func tagFields(redact bool) map[string]string {
	f := map[string]string{
		"model":         "a loaded token classifier's id or name",
		"input":         "a string or an array of strings, none empty; a text longer than the model reads at once is read in overlapping windows",
		"labels":        "keep only these entities (a label's B-/I- prefix dropped)",
		"ignore_labels": "drop these entities; absent drops O",
		"min_score":     "drop a span whose score is below it",
		"aggregation":   "simple (default: consecutive tokens of one entity are one span) or none (a span a token)",
		"form":          "accepted and ignored",
		"mask":          "accepted and ignored",
	}
	if redact {
		f["form"] = "what a span is written as, {label} its entity; default [{label}]"
		f["mask"] = "one character each of a span's characters is written as, in place of form"
	}
	return f
}
