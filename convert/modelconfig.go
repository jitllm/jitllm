package convert

import (
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"maps"
	"os"
	"path/filepath"
	"slices"

	"github.com/jitllm/jitllm/convert/meta"
	"github.com/jitllm/jitllm/format/jlm"
)

// applyModelConfig states what a GGUF dropped from the publisher's
// config.json (WithModelConfig): a LongRoPE's factors as the
// rope_factors_short/long tensors, the original context the long ones turn
// past and the magnitude. A GGUF that carries its factors keeps them. One
// that names LongRoPE and carries none is refused without the option: what
// it would run is not the model's rotary.
func (o *options) applyModelConfig(f *meta.File, s *source, src string) error {
	lib, err := readRotary()
	if err != nil {
		return err
	}
	var named *rotaryMethod
	if kv, ok := f.Key("rope.scaling.type"); ok {
		v, _ := kv.String()
		if m, _ := lib.method(v); m != nil && m.HF != nil && len(m.HF.Factors) > 0 {
			named = m
		}
	}
	for i := range s.Tensors {
		if s.Tensors[i].Role == jlm.RoleRopeFactorsShort {
			return nil
		}
	}
	if o.modelConfig == "" {
		if named != nil {
			return fmt.Errorf("convert: %s names %s and carries none of its factors (a GGUF "+
				"of this architecture holds none): give the publisher's config.json (WithModelConfig, "+
				"jitllm convert -config)", src, named.Describe)
		}
		return nil
	}
	c, err := modelConfigOf(o.modelConfig)
	if err != nil {
		return err
	}
	mc := &Config{Config: s.Config}
	ts, err := modelConfigFactors(c, mc)
	if err != nil {
		return err
	}
	for x := range mc.took {
		take(o.taken, x)
	}
	if len(ts) == 0 {
		if named != nil {
			return fmt.Errorf("convert: %s names %s and %s states none", src, named.Describe, c.path)
		}
		return nil
	}
	s.Tensors = append(s.Tensors, ts...)
	return nil
}

// modelConfigFactors states on cfg what c's rope_scaling states by a method
// with per-pair factor lists (rotaryMethod.Factors): the lists as
// rope_factors_short and rope_factors_long, the magnitude and the fields the
// method keeps. A scaling of any other method states nothing here.
func modelConfigFactors(c *hfConfig, cfg *Config) ([]jlm.Tensor, error) {
	if len(c.RopeScaling) == 0 || string(c.RopeScaling) == "null" {
		return nil, nil
	}
	var obj map[string]any
	if err := json.Unmarshal(c.RopeScaling, &obj); err != nil {
		return nil, fmt.Errorf("convert: %s: rope_scaling: %w", c.path, err)
	}
	top := map[string]any{}
	for k, raw := range c.keys {
		var v any
		if err := json.Unmarshal(raw, &v); err != nil {
			return nil, fmt.Errorf("convert: %s: %s: %w", c.path, k, err)
		}
		top[k] = v
	}
	r, err := rotaryScaling(cfg, obj, func(p string) any { return top[p] }, nil)
	if errors.Is(err, ErrNotImplemented) || err == nil && (r == nil || len(r.src.Factors) == 0) {
		return nil, nil
	}
	if err != nil {
		return nil, fmt.Errorf("convert: %s: %w", c.path, err)
	}
	ok, err := r.holds(cfg)
	if err != nil {
		return nil, fmt.Errorf("convert: %s: %w", c.path, err)
	}
	if !ok {
		return nil, nil
	}
	ts, err := r.settle(cfg)
	if err != nil {
		return nil, fmt.Errorf("convert: %s: %w", c.path, err)
	}
	return ts, nil
}

// modelConfigOf reads path, a config.json or the directory holding one; a
// vision-language model's text model is its text_config where the top level
// states no rotary scaling.
func modelConfigOf(path string) (*hfConfig, error) {
	fi, err := os.Stat(path)
	if err != nil {
		return nil, fmt.Errorf("convert: model config: %w", err)
	}
	dir := path
	if !fi.IsDir() {
		if filepath.Base(path) != "config.json" {
			return nil, fmt.Errorf("convert: model config: %s is not a config.json", path)
		}
		dir = filepath.Dir(path)
	}
	c, err := readHFConfig(dirFiles(dir))
	if err != nil {
		return nil, err
	}
	if len(c.RopeScaling) > 0 && string(c.RopeScaling) != "null" {
		return c, nil
	}
	raw, ok := c.keys["text_config"]
	if !ok {
		return c, nil
	}
	t := &hfConfig{path: c.path + ":text_config"}
	if err := json.Unmarshal(raw, t); err != nil {
		return nil, fmt.Errorf("convert: %s: %w", t.path, err)
	}
	if err := json.Unmarshal(raw, &t.keys); err != nil {
		return nil, fmt.Errorf("convert: %s: %w", t.path, err)
	}
	return t, nil
}

// applyGenerationConfig states the draw from the publisher's
// generation_config.json beside its config.json (WithModelConfig), where one
// is there: what the model's own generate runs, read as a safetensors
// directory's is (hfGeneration), in place of what the GGUF's keys and its
// family's statement give. The GGUF's writer copied its keys from that file,
// when it copied any; the file is the authority (RULE 7m).
func (o *options) applyGenerationConfig(s *source) error {
	if o.modelConfig == "" || s.Config == nil || s.Config.Generation == nil {
		return nil
	}
	dir := o.modelConfig
	if fi, err := os.Stat(dir); err == nil && !fi.IsDir() {
		dir = filepath.Dir(dir)
	}
	if _, err := os.Stat(filepath.Join(dir, "generation_config.json")); errors.Is(err, fs.ErrNotExist) {
		return nil
	} else if err != nil {
		return fmt.Errorf("convert: %w", err)
	}
	g, err := hfGeneration(dirFiles(dir))
	if err != nil {
		return err
	}
	s.Config.Generation = g
	return nil
}

// applyProcessorConfig states the tower's resampling filter from the
// publisher's preprocessor_config.json beside its config.json
// (WithModelConfig), where the mmproj names none: LiquidAI's LFM2-VL files
// carry no image_resize_algo, and the processor resamples as its
// preprocessor_config says, not as its class defaults. Pillow's 2 is
// bilinear and 3 bicubic; a config stating neither leaves the file's. Its
// size.longest_edge is the longer side a tiling processor resizes a
// picture to before it cuts it (Idefics3's), the statement's v.longest_edge
// in place of the mmproj's (visionGeom); its max_image_size.longest_edge,
// the tile, is the tower's square or the config is refused.
func (o *options) applyProcessorConfig(v *vision) error {
	if o.modelConfig == "" || v == nil {
		return nil
	}
	dir := o.modelConfig
	if fi, err := os.Stat(dir); err == nil && !fi.IsDir() {
		dir = filepath.Dir(dir)
	}
	path := filepath.Join(dir, "preprocessor_config.json")
	raw, err := os.ReadFile(path)
	if errors.Is(err, fs.ErrNotExist) {
		return nil
	}
	if err != nil {
		return fmt.Errorf("convert: %w", err)
	}
	var p applyProcessorConfigP
	if err := json.Unmarshal(raw, &p); err != nil {
		return fmt.Errorf("convert: %s: %w", path, err)
	}
	if p.Size != nil && p.Size.LongestEdge > 0 {
		if p.MaxImage != nil && p.MaxImage.LongestEdge != int32(v.ImageSize) {
			return fmt.Errorf("convert: %s cuts tiles of %d and the tower reads squares of %d", path,
				p.MaxImage.LongestEdge, v.ImageSize)
		}
		o.longestEdge = p.Size.LongestEdge
	}
	if p.Resample == nil {
		return nil
	}
	switch *p.Resample {
	case 2:
		v.Flags &^= jlm.FlagBicubicResample
	case 3:
		v.Flags |= jlm.FlagBicubicResample
	}
	return nil
}

type applyProcessorConfigP struct {
	Resample *int  `json:"resample"`
	Size     *edge `json:"size"`
	MaxImage *edge `json:"max_image_size"`
}

// stateAbsentKeys states each key a GGUF f does not carry from the
// publisher's config.json (WithModelConfig), as the library file of its
// class maps the config onto the keys (its keys and its sliding window):
// what the converter that wrote f did not state. A key the config does not
// state either stays absent.
func (o *options) stateAbsentKeys(f *meta.File, sup ...*modelJSON) error {
	if o.modelConfig == "" {
		return nil
	}
	c, err := modelConfigOf(o.modelConfig)
	if err != nil {
		return err
	}
	lib, err := modelLibrary()
	if err != nil {
		return err
	}
	var mj *modelJSON
	for _, n := range c.Architectures {
		if i := slices.IndexFunc(sup, func(s *modelJSON) bool { return slices.Contains(s.Classes, n) }); i >= 0 {
			mj = sup[i]
			break
		}
		if mj = lib[n]; mj != nil {
			break
		}
	}
	if mj == nil || mj.Config.Arch != f.Arch() {
		return nil
	}
	env, err := mj.env(c)
	if err != nil {
		return err
	}
	eval := func(what, src string) (any, error) {
		n, err := parseExpr(src)
		if err != nil {
			return nil, fmt.Errorf("convert: %s: %s: %w", mj.name, what, err)
		}
		v, err := evalMJ(n, env)
		if err != nil {
			return nil, fmt.Errorf("convert: %s: %s: %s: %w", c.path, mj.name, what, err)
		}
		return v, nil
	}
	ns := f.Arch() + "."
	for _, k := range slices.Sorted(maps.Keys(mj.Config.Keys)) {
		if _, ok := f.KV[ns+k]; ok {
			continue
		}
		spec, states, err := mj.keySpec(c.path, k, eval)
		if err != nil {
			return err
		}
		if !states {
			continue
		}
		v, err := mj.keyValue(c.path, k, spec, eval)
		if errors.As(err, new(absentKeyError)) {
			continue
		}
		if err != nil {
			return err
		}
		f.KV[ns+k] = v
	}
	if _, ok := f.KV[ns+"attention.sliding_window"]; ok || mj.Config.Window == nil {
		return nil
	}
	w, err := mj.windowSize(c.path, eval)
	if err != nil {
		return err
	}
	f.KV[ns+"attention.sliding_window"] = meta.MakeUint(w)
	return nil
}

type edge struct {
	LongestEdge int32 `json:"longest_edge"`
}
