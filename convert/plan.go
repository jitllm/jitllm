package convert

import (
	"fmt"
	"io/fs"
	"maps"
	"os"
	"slices"
	"strings"

	"github.com/jitllm/jitllm/convert/safetensors"
	"github.com/jitllm/jitllm/format/jlm"
)

// ShardPlan is what converting a safetensors model would write, decided from
// the shards' headers alone (PlanShards).
type ShardPlan struct {
	Header *jlm.Header
	// Config is the container's config, its blocks' and front's graphs as
	// the conversion states them.
	Config *jlm.Config
	// Size is the container's length in bytes.
	Size uint64
	// ByType is the container's tensor bytes by type, planes aligned.
	ByType map[jlm.Type]uint64
	// Ignored is what the statement names and the container does not carry,
	// by the entry that names it and how many tensors it covers. A count
	// alone cannot be read against the checkpoint: it says that something
	// was left behind and never what.
	Ignored []PlanIgnored
}

// PlanIgnored is one entry of a statement's ignore list and the source
// tensors it leaves behind: Named is the prefix of a subtree, or the whole
// name of a tensor the list names one by one.
type PlanIgnored struct {
	Named string
	Count int
}

// PlanSafetensors is PlanShards for a model on the disk, src as
// FromSafetensors takes it.
func PlanSafetensors(src string, opts ...Option) (*ShardPlan, error) {
	dir, paths, err := hfShards(src)
	if err != nil {
		return nil, err
	}
	var open []*safetensors.File
	defer func() {
		for _, f := range open {
			f.Close()
		}
	}()
	for _, p := range paths {
		f, err := safetensors.Open(p)
		if err != nil {
			return nil, err
		}
		open = append(open, f)
	}
	return PlanShards(os.DirFS(dir), dir, open, opts...)
}

// PlanShards runs the whole conversion of shards up to the first byte of a
// tensor -- the config, the vocabulary, every name identified or refused,
// every shape checked, the layout decided -- reading only the headers: each
// tensor reads as zeros of its length (safetensors.File.Headers), so a remote
// repository transfers nothing past them. A conversion that plans cleanly
// cannot be refused later on anything a header decides.
func PlanShards(meta fs.FS, name string, shards []*safetensors.File, opts ...Option) (*ShardPlan, error) {
	hs := make([]*safetensors.File, len(shards))
	for i, f := range shards {
		hs[i] = f.Headers()
	}
	var o options
	for _, fn := range opts {
		fn(&o)
	}
	dir := hfDir{meta, name}
	lib, err := projectorsIn(dir, o.projectors)
	if err != nil {
		return nil, err
	}
	s, err := hfSourceWith(dir, hs, o.modelJSON, o.textOnly, lib, o.taken, o.statedSource, nil)
	if err != nil {
		return nil, err
	}
	if o.head != "" {
		return nil, fmt.Errorf("convert: WithHead joins a GGUF head to a GGUF; %s is safetensors", name)
	}
	if o.q8 {
		if err := quantizeMatrices(s); err != nil {
			return nil, err
		}
	}
	// FromShards' steps before the write, each of which the header carries.
	if err := o.applyChatTemplate(s); err != nil {
		return nil, err
	}
	if err := o.applyStated(s); err != nil {
		return nil, err
	}
	s.Origin = originOf(name, shards)
	stateToolForm(s, o.taken)
	st, err := s.stated()
	if err != nil {
		return nil, err
	}
	h, size, err := jlm.Plan(st, jlm.Fingerprint{Writer: jlm.WriterID()})
	if err != nil {
		return nil, err
	}
	p := &ShardPlan{Header: h, Config: s.Config, Size: size, ByType: map[jlm.Type]uint64{}}
	for i := range s.Tensors {
		t := &s.Tensors[i]
		n, err := jlm.StoredBytes(t.Type, t.Dims, t.NDim)
		if err != nil {
			return nil, err
		}
		p.ByType[t.Type] += n
	}
	// What the source carries, by dtype: hfSourceOf has refused every name it
	// could not place, so a name identify cannot place here is one a gather
	// or the MXFP4 merge consumed.
	hc, err := readHFConfig(dir)
	if err != nil {
		return nil, err
	}
	ha, err := hfArchFor(dir, hc, o.modelJSON, lib)
	if err != nil {
		return nil, err
	}
	ha.textOnly = o.textOnly
	by := map[string]int{}
	for _, f := range shards {
		for i := range f.Tensors {
			t := &f.Tensors[i]
			if strings.HasSuffix(t.Name, ctPacked) || strings.HasSuffix(t.Name, ctScale) {
				continue
			}
			if n := ha.ignoredBy(t.Name); n != "" {
				by[n]++
			}
		}
	}
	for _, n := range slices.Sorted(maps.Keys(by)) {
		p.Ignored = append(p.Ignored, PlanIgnored{Named: n, Count: by[n]})
	}
	return p, nil
}
