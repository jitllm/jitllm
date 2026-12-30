package catalog

import (
	"encoding/binary"
	"fmt"
	"os"

	"github.com/jitllm/jitllm/format/jlm"
)

// Magic is the container's first eight bytes.
func Magic() [8]byte { return [8]byte{'J', 'I', 'T', 'L', 'L', 'M', 0, 0} }

// ReadVersion reads a container's format version from its first twelve bytes.
//
// Staleness is read structurally, not matched out of jlm.Open's error
// message: the magic and version are the file's first twelve bytes.
func ReadVersion(path string) (uint32, error) {
	f, err := os.Open(path)
	if err != nil {
		return 0, err
	}
	defer f.Close()

	var b [12]byte
	if _, err := f.ReadAt(b[:], 0); err != nil {
		return 0, fmt.Errorf("catalog: %s is too short to be a container: %w", path, err)
	}
	if [8]byte(b[0:8]) != Magic() {
		return 0, fmt.Errorf("catalog: %s is not a jlm container (magic %q)", path, b[0:8])
	}
	return binary.LittleEndian.Uint32(b[8:12]), nil
}

// HasStatedRun reports whether the container at path carries a run beside the
// trunk, for a stale container too, which jlm.Open refuses: it is
// jlm.HasStatedRun. One-click reconvert uses it so a model that reads more
// than tokens does not come back text-only.
func HasStatedRun(path string) (runs, known bool, err error) { return jlm.HasStatedRun(path) }

// Probe fills a container entry's description.
//
// It is cheap: jlm.Open reads the header, config, vocabulary and tensor table
// and no pages, so a whole directory can be probed. A failure is recorded in
// the entry rather than returned, since a stale container is exactly what the
// row has to show.
func Probe(e *Entry) {
	e.Probed = true
	e.ProbeErr = ""

	if e.Kind != KindContainer {
		return
	}

	v, err := ReadVersion(e.Path)
	if err != nil {
		e.ProbeErr = err.Error()
		return
	}
	e.Version = v
	e.Stale = v != CurrentVersion
	if e.Stale {
		e.ProbeErr = fmt.Sprintf("container is v%d, this build reads v%d -- reconvert", e.Version, CurrentVersion)
		return
	}

	f, err := jlm.Open(e.Path)
	if err != nil {
		e.ProbeErr = err.Error()
		return
	}
	defer f.Close()

	h := f.H
	e.PageSize, e.NBlocks = max(h.PageSize, h.RunPageSize), h.NBlocks+h.NRunBlocks
	e.BlockPageBytes = uint64(h.NBlocks)*h.PageSize + uint64(h.NRunBlocks)*h.RunPageSize
	e.DenseBytes = h.DenseLen
	e.ChunkBytes = f.ChunkBytes()
	e.StreamGroups = uint32(f.StreamGroups())
	e.Writer = f.FP.Writer

	if c := f.Config(); c != nil {
		e.NLayer, e.NEmbd, e.NCtx, e.NVocab = c.NLayer, c.NEmbd, c.NCtx, c.NVocab
		e.NExpert, e.NExpertUsed = c.NExpert, c.NExpertUsed
	}
	e.HasVision = f.StatesAPicture()
	if e.Quant == "" {
		e.Quant = QuantFromTensors(f.Entries())
	}
	if v := f.Vocab(); v != nil {
		e.HasChat = len(v.Templates) > 0
	}
}

// MoE reports whether the entry is a mixture of experts.
func (e Entry) MoE() bool { return e.NExpert > 1 }
