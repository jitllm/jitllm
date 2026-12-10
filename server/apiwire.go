package server

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"time"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/internal/localserver"
)

// ModelCard is what a model's container states, loaded or not: the /api
// routes' show, tags and ps read it.
type ModelCard struct {
	// Name is the id the model answers to: a loaded model's id, else its
	// file's stem.
	Name     string
	Path     string
	Size     uint64
	Modified time.Time
	Aliases  []string
	// Quant is the weights' dominant type (jlm.QuantName), Params how many
	// weights the container holds.
	Quant  string
	Params uint64
	// Context is the context the model was trained for.
	Context, Embedding, Blocks, Vocab int
	// Template is the default chat template, "" for a model with none.
	Template string
	// Generation is the draw the container states, nil where it states none.
	Generation   *jlm.Generation
	Capabilities []string
	Loaded       bool
	// DeviceBytes is the weight pages a loaded model's instance holds on a
	// device.
	DeviceBytes uint64
}

// ShowModel is the card of the model name names: loaded, or a container in
// the models folder.
func (e *Engine) ShowModel(name string) (ModelCard, error) {
	if name == "" {
		return ModelCard{}, fmt.Errorf("%w: model is required", ErrInvalid)
	}
	var c ModelCard
	if lm := e.loadedNamed(name); lm != nil {
		c.Name, c.Path, c.Loaded = lm.id, lm.path, true
		if lm.inst != nil {
			c.DeviceBytes = lm.m.PageSize() * uint64(instBlocks(lm))
		}
	} else {
		f, ok, err := e.findOrImport(name)
		if err != nil {
			return c, err
		}
		if !ok {
			return c, fmt.Errorf("%w: no model %q is loaded or in the models folder %s", ErrNotFound, name, e.ModelDir())
		}
		c.Name, c.Path = localserver.Stem(filepath.Base(f.Path)), f.Path
	}
	fi, err := os.Stat(c.Path)
	if err != nil {
		return c, err
	}
	c.Size, c.Modified, c.Aliases = uint64(fi.Size()), fi.ModTime(), e.aliasesOf(c.Path)
	d := e.details.get(c.Path, probeContainer)
	if d.convert != "" {
		return c, fmt.Errorf("%w: model %q does not open: reconvert it: %s", ErrInvalid, name, d.convert)
	}
	c.Quant, c.Params, c.Context, c.Embedding, c.Blocks, c.Vocab = d.quant, d.params, int(d.ctx), d.embd, d.blocks, d.vocab
	c.Template, c.Generation, c.Capabilities = d.template, d.generation, d.caps
	return c, nil
}

// Unload unloads the loaded model name names, refused with ErrInUse while a
// session holds it.
func (e *Engine) Unload(name string) error {
	lm := e.loadedNamed(name)
	if lm == nil {
		return fmt.Errorf("%w: no loaded model %q", ErrNotFound, name)
	}
	_, err := e.UnloadModel(lm.id, false)
	return err
}

// AddAlias names the model name names by alias too.
func (e *Engine) AddAlias(name, alias string) error {
	_, err := e.SetModelOptions(name, []string{alias}, nil, nil)
	return err
}

// RemoveModel takes name out of the models folder: an alias is dropped from
// its container, and a container's own name deletes the file, unloading it
// first, refused with ErrInUse while a session holds it. A model loaded from
// outside the folder is not the folder's to delete.
func (e *Engine) RemoveModel(name string) error {
	f, ok, err := e.findFile(name)
	if err != nil {
		return err
	}
	if !ok {
		if lm := e.loadedNamed(name); lm != nil {
			return fmt.Errorf("%w: model %q was loaded from %s, outside the models folder %s: unload it instead",
				ErrInvalid, name, lm.path, e.ModelDir())
		}
		return fmt.Errorf("%w: no model %q in the models folder %s", ErrNotFound, name, e.ModelDir())
	}
	key := filepath.Base(f.Path)
	if name != key && name != localserver.Stem(key) {
		_, err := e.SetModelOptions(name, nil, []string{name}, nil)
		return err
	}
	for _, lm := range e.Models() {
		if filepath.Clean(lm.path) == filepath.Clean(f.Path) {
			if _, err := e.UnloadModel(lm.id, false); err != nil {
				return err
			}
		}
	}
	e.libMu.Lock()
	defer e.libMu.Unlock()
	if err := os.Remove(f.Path); err != nil && !errors.Is(err, fs.ErrNotExist) {
		return err
	}
	st, err := localserver.ReadState(e.ModelDir())
	if err != nil {
		return err
	}
	if _, ok := st.Models[key]; !ok {
		return nil
	}
	delete(st.Models, key)
	return localserver.WriteState(e.ModelDir(), st)
}

// Version is the build's version.
func (e *Engine) Version() string { return e.cfg.Version }
