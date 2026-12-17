package modelstore

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"

	"github.com/jitllm/jitllm/convert"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/internal/localserver"
)

// Plan is what importing a model converts and states.
type Plan struct {
	GGUF, Projector string
	// Sampling is the parameters' draw by generation.json's names
	// (convert.WithSampling), Stops their stop pieces.
	Sampling map[string]float64
	Stops    []string
	// Notes are what the import does not carry, and why.
	Notes []string
	// Key names the layers the import reads.
	Key string
}

// sampled are the parameters stated as the container's draw, by the name
// the converter takes each under.
func sampled() map[string]string {
	return map[string]string{"temperature": "temperature", "top_k": "top_k", "top_p": "top_p", "min_p": "min_p",
		"typical_p": "typical_p", "repeat_penalty": "repetition_penalty"}
}

// Plan reads m's layers: its one model GGUF and at most one projector, its
// parameters, and the layers the container has no place for, each a note.
// An adapter layer is refused: the converter merges no LoRA into a GGUF.
func (m *Model) Plan() (*Plan, error) {
	p := &Plan{}
	h := sha256.New()
	for _, l := range m.Layers {
		fmt.Fprintf(h, "%s %s\n", l.Kind(), l.Digest)
	}
	p.Key = hex.EncodeToString(h.Sum(nil))
	models, projs := m.layers("model"), m.layers("projector")
	switch {
	case len(models) != 1:
		return nil, fmt.Errorf("modelstore: %s: the manifest has %d model layers; an import converts one GGUF", m.Ref, len(models))
	case len(projs) > 1:
		return nil, fmt.Errorf("modelstore: %s: the manifest has %d projector layers; a container carries one segment", m.Ref, len(projs))
	case len(m.layers("adapter")) > 0:
		return nil, fmt.Errorf("modelstore: %s: the manifest carries an adapter layer, and the converter merges no LoRA "+
			"adapter into a GGUF; merge it into the weights first", m.Ref)
	}
	var err error
	if p.GGUF, err = m.Blob(models[0]); err != nil {
		return nil, err
	}
	if len(projs) == 1 {
		if p.Projector, err = m.Blob(projs[0]); err != nil {
			return nil, err
		}
	}
	params, err := m.text("params")
	if err != nil {
		return nil, err
	}
	if params != "" {
		var kv map[string]json.RawMessage
		if err := json.Unmarshal([]byte(params), &kv); err != nil {
			return nil, fmt.Errorf("modelstore: %s: the params layer: %w", m.Ref, err)
		}
		var dropped []string
		for _, k := range slices.Sorted(maps.Keys(kv)) {
			if name, ok := sampled()[k]; ok {
				var x float64
				if err := json.Unmarshal(kv[k], &x); err != nil {
					return nil, fmt.Errorf("modelstore: %s: the params layer's %s is not a number", m.Ref, k)
				}
				if p.Sampling == nil {
					p.Sampling = map[string]float64{}
				}
				p.Sampling[name] = x
				continue
			}
			if k == "stop" {
				if err := json.Unmarshal(kv[k], &p.Stops); err != nil {
					return nil, fmt.Errorf("modelstore: %s: the params layer's stop is not a list of strings", m.Ref)
				}
				continue
			}
			dropped = append(dropped, k)
		}
		if len(dropped) > 0 {
			p.Notes = append(p.Notes, fmt.Sprintf("parameters %s are not carried: the container states a draw "+
				"(temperature, top_k, top_p, min_p, typical_p, repeat_penalty) and stop tokens, and a request "+
				"states the rest", strings.Join(dropped, ", ")))
		}
	}
	for kind, why := range map[string]string{
		"template": "the store's chat template is a Go template, which this engine does not run: the GGUF's own " +
			"chat template is kept",
		"system":   "the store's system prompt is not carried: the container has no place for one; send it as the request's system message",
		"messages": "the store's example messages are not carried",
		"license":  "the license layer is not carried; it stays in the store",
	} {
		if len(m.layers(kind)) > 0 {
			p.Notes = append(p.Notes, why)
		}
	}
	slices.Sort(p.Notes)
	return p, nil
}

// FileName is the container an import of r writes in the models folder:
// its name, without a registry host, with each separator an underscore.
func FileName(r Ref) string {
	r.Host = ""
	return strings.NewReplacer("/", "_", ":", "_").Replace(r.String()) + ".jlm"
}

// Imported is the container in modelsDir an import of name wrote, "" when
// name names none. The caller holds the state file's lock.
func Imported(modelsDir, name string) (string, error) {
	r, err := ParseRef(name)
	if err != nil {
		return "", nil
	}
	file := FileName(r)
	if !filepath.IsLocal(file) {
		return "", nil
	}
	st, err := localserver.ReadState(modelsDir)
	if err != nil {
		return "", err
	}
	r.Host = ""
	e := st.Models[file]
	if e == nil || !strings.HasPrefix(e.Imported, r.String()+" ") {
		return "", nil
	}
	if _, err := os.Stat(filepath.Join(modelsDir, file)); err != nil {
		return "", nil
	}
	return filepath.Join(modelsDir, file), nil
}

// Result is one import's outcome.
type Result struct {
	Ref Ref
	// Name is the name the container answers to: Ref without its registry.
	Name string
	Path string
	// Converted is false for a container already imported from the same
	// layers.
	Converted bool
	Notes     []string
}

// loadable reports whether path opens as this build's container.
func loadable(path string) bool {
	f, err := jlm.Open(path)
	if err != nil {
		return false
	}
	f.Close()
	return true
}

// Import converts the model name names in stores into modelsDir, under
// FileName and with its name as an alias. A container imported from the
// same layers and still loadable is kept: the second import of a tag
// converts nothing. A file at that name that no import of name wrote is
// refused rather than overwritten. state, held around each read and write
// of the folder's state file, orders them with the caller's own.
func Import(stores []string, name, modelsDir string, fp jlm.Fingerprint, state *sync.Mutex) (*Result, error) {
	m, err := Find(stores, name)
	if err != nil {
		return nil, err
	}
	p, err := m.Plan()
	if err != nil {
		return nil, err
	}
	file := FileName(m.Ref)
	if !filepath.IsLocal(file) {
		return nil, fmt.Errorf("modelstore: %s leaves the models folder", file)
	}
	short := Ref{Namespace: m.Ref.Namespace, Model: m.Ref.Model, Tag: m.Ref.Tag}.String()
	res := &Result{Ref: m.Ref, Name: short, Path: filepath.Join(modelsDir, file), Notes: p.Notes}
	if m.Ref.Namespace != defaultNamespace {
		res.Notes = append(res.Notes, fmt.Sprintf("an alias holds no slash, so %s is named by its file, %s", short, localserver.Stem(file)))
	}
	want := short + " " + p.Key
	state.Lock()
	st, err := localserver.ReadState(modelsDir)
	state.Unlock()
	if err != nil {
		return nil, err
	}
	prev := ""
	if e := st.Models[file]; e != nil {
		prev = e.Imported
	}
	if prev == want && loadable(res.Path) {
		return res, nil
	}
	if from, _, _ := strings.Cut(prev, " "); prev != "" && from != short {
		return nil, fmt.Errorf("modelstore: %s was imported from %s, not %s: move it before importing %s",
			res.Path, from, short, short)
	}
	if _, err := os.Stat(res.Path); prev == "" && err == nil {
		return nil, fmt.Errorf("modelstore: %s exists and no import of %s wrote it: move it before importing %s",
			res.Path, short, short)
	} else if err != nil && !errors.Is(err, fs.ErrNotExist) {
		return nil, err
	}
	if err := os.MkdirAll(modelsDir, 0o755); err != nil {
		return nil, err
	}
	var opts []convert.Option
	if len(p.Sampling) > 0 {
		opts = append(opts, convert.WithSampling(p.Sampling))
	}
	if len(p.Stops) > 0 {
		opts = append(opts, convert.WithStopPieces(p.Stops))
	}
	if _, err := convert.FromGGUFs(p.GGUF, p.Projector, res.Path, fp, opts...); err != nil {
		return nil, fmt.Errorf("modelstore: %s: %w", short, err)
	}
	res.Converted = true
	notes, err := carried(res.Path, p.Stops)
	if err != nil {
		return nil, err
	}
	res.Notes = append(res.Notes, notes...)
	state.Lock()
	defer state.Unlock()
	if m.Ref.Namespace == defaultNamespace {
		if _, err := localserver.AddAlias(modelsDir, file, short); err != nil {
			res.Notes = append(res.Notes, fmt.Sprintf("the alias %s is not kept: %v", short, err))
		}
	}
	if st, err = localserver.ReadState(modelsDir); err != nil {
		return nil, err
	}
	e := st.Models[file]
	if e == nil {
		e = &localserver.ModelState{}
		st.Models[file] = e
	}
	e.Imported = want
	return res, localserver.WriteState(modelsDir, st)
}

// carried reads back what the container states of the import: a stop piece
// that is not one token of its vocabulary, and a model with no chat
// template, are notes.
func carried(path string, stops []string) ([]string, error) {
	f, err := jlm.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	v := f.Vocab()
	if v == nil {
		return nil, nil
	}
	var notes, missed []string
	for _, piece := range stops {
		id := slices.Index(v.Tokens, piece)
		if id < 0 || (int32(id) != v.EOS && !slices.Contains(v.Stop, int32(id))) {
			missed = append(missed, fmt.Sprintf("%q", piece))
		}
	}
	if len(missed) > 0 {
		notes = append(notes, fmt.Sprintf("stop %s not carried: not one token of the vocabulary; send it as a request's stop", strings.Join(missed, ", ")))
	}
	if len(v.Templates) == 0 {
		notes = append(notes, "the GGUF carries no chat template: a chat request is refused, a raw prompt runs")
	}
	return notes, nil
}
