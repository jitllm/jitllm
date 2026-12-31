// Package jlm is jitllm's own model container: weights already in the
// device layout, one page per block, the tokenizer travelling with them.
//
// The point is that the runtime stops computing anything about layout. Every
// kernel wants weights transposed so element u of consecutive rows is adjacent
// (kernels/pack.go); repacking a GGUF at page-in ran far slower than the upload
// and dominated inference on a model too big for the card. Converting once
// removes the term: a page-in is a write of a slice of the file.
//
// One page is one block, and the page table states where each lies and how
// many bytes it takes, padding included, fixed at conversion: addressing is a
// lookup and the slot arithmetic has no estimate in it.
//
// The device layout is backend-independent: PackWeights takes no target, so
// one container serves CUDA, Vulkan, Metal and the host (scripts/three-way.sh
// runs one model across ptx and spirv devices at once, token-identical to the
// CPU). Formats not yet at native width cost extra bytes over their GGUF; see
// oracle.TestPackedPayloadIsNativeWidth.
package jlm

import (
	"encoding/binary"
	"fmt"
	"runtime/debug"
)

// Ext is the container's file extension, and the only weight format the engine
// runs. A source format reaches convert/ and nothing else.
const Ext = ".jlm"

// Magic is the first 8 bytes of every container and never changes.
//
// The version is a separate field, not part of the magic: "is this ours" and
// "can we read it" are different questions, and a magic that changed per
// revision reported a real container as "not a jlm container".
const Magic = "JITLLM\x00\x00"

// Version is the container revision, stored as a u32 at offset 8. Bump it for
// any layout change: the reader opens only this version, and a container of
// any other is made again from its source (jitllm convert). The version covers where bytes live as
// well as what they mean: a structure read with the wrong placement rules finds
// an empty span, not an error (v8/v9 moved tensors into the dense region).
//
// Revisions, newest first, each of which a previous reader would misread:
//
//	v40  one block space: a page table of every block page's offset and
//	     size, a record of every block's facts (Config.Geoms), one graph
//	     table over every block, one role vocabulary, and every program
//	     outside the blocks in the front table, what its input and output
//	     read and write stated by its input and output ops
//	v38  a run of blocks states what its blocks ARE -- heads, head width,
//	     norm, epsilon, score scale, activation, rotary, windows -- in its own
//	     record, as the trunk states the same facts, rather than in a block
//	     record hanging off its statement
//	v37  a run of blocks carries no label for what it reads: its statement
//	     says it (BlockRun.Decodes), so the record is one byte a run shorter
//	v36  a run of blocks carries the statement it runs, and the container
//	     holds no record named for a kind of input
//	v34  the config record may state the parts outside the blocks (Front):
//	     the head, the input rows, the readout, the prediction blocks' entry
//	     and head, each a graph the engine decodes
//	v33  the config record keeps no count of prediction blocks, which are
//	     the blocks the graph statement states past the trunk
//	     (PredictionBlocks)
//	v32  a pre-tokenizer stage may be its Split's own pattern (PrePattern),
//	     the regex and its invert flag in the vocab record's last tail
//	v31  the config record names no architecture: its first two bytes are
//	     zero, and what a block does is what the record and the tensors state
//	v30  the audio tower's depthwise bias folded into RoleConvBNShift
//	v29  a row table (RowTable) after the page arrays, read a row at a time,
//	     and TypeIQ4NL
//	v28  multi-token-prediction blocks kept after the trunk, counted in the
//	     config record until v33, and the roles that make one (role codes
//	     124 to 129, RolePredictProj and its siblings)
//	v27  Q4_K/Q5_K sub-block scales and minima packed as a 96-bit stream, the
//	     GGUF's own 12 bytes (kernels.ScStream)
//	v26  a mixture's experts split out of the block page into a third page
//	     array, one page per (block, expert), evicted LRU
//	v25  a fourth bool per pre-tokenizer stage: HanRuns (kimi-k2)
//	v24  MXFP4's E8M0 block scale stored as a byte
//	v22  YaRN's four numbers and a linear rotary factor in the config record
//	v21  StreamGroups in the header
//	v20  the pager's fill granularity in the header (see chunkFor)
//	v19  three bools per pre-tokenizer stage: CaseRuns, SuffixContract,
//	     PunctSlash (o200k)
//	v18  gemma2's two logit softcaps in the config record
//	v16  the CLIP vision roles and the native Q5_K payload, merged
//	v14  Q4_0/Q8_0 pair two rows' f16 scales in one d word, so the half is
//	     known at emit time from the row index (kernels.DIndex)
//	v6   the container speaks only its own vocabulary: type codes, (role,
//	     block, index) identity, a typed config and pre-tokenizer stages
//	v5   Q6_K's payload is a 4-bit plus a 2-bit plane
//	v3   no tensor is in GGUF layout
const Version = 40

// HeaderBytes is the fixed header. Everything after it is located by offset.
// It is 192 because every offset in this header is u64; squeezing offsets
// into u32 silently truncates a container over 4 GiB.
const HeaderBytes = 192

// Align is the alignment of every span in the file.
//
// 4096 matches Vulkan's minImportedHostPointerAlignment on common devices,
// so an aligned buffer imports with no copy, and page-granular eviction can
// drop a span without straddling.
const Align = 4096

// DenseBlock is the block index of a tensor that belongs to no block -- the
// embedding, the output projection, the final norm.
//
// They are read every token whatever the pager does, so they live in their
// own dense region outside the page array rather than in a block page.
const DenseBlock = -1

// Header is the fixed prefix. All offsets are absolute file offsets.
type Header struct {
	// NBlocks is the block pages: page b is the page table's entry b, its
	// offset and size in the file (PageOff, PageSize).
	NBlocks  uint32
	NTensors uint32
	CfgOff   uint64 // jlm.Config, the typed model description
	CfgLen   uint64
	VocOff   uint64 // jlm.Vocab, the tokenizer
	VocLen   uint64
	TabOff   uint64 // the tensor table
	TabLen   uint64
	// PagesOff is the page table: NBlocks entries of an offset and a size,
	// each Align-aligned. A size is not a kind: the pages are one array
	// whatever rows reach their blocks, and their sizes differ where their
	// blocks' do.
	PagesOff uint64
	DataOff  uint64 // the first block page, Align-aligned
	DenseOff uint64 // non-block weights
	DenseLen uint64
	FPOff    uint64 // what this file was tuned against; see Fingerprint
	FPLen    uint64
	// Chunk is the pager's fill granularity for this container, computed from
	// its own geometry at conversion. See jlm.chunkFor for why it is a stored
	// property of the model rather than a package default.
	Chunk uint64
	// StreamGroups is how many pieces a streamed block's routed selection
	// should be uploaded in. See jlm.streamGroupsFor.
	StreamGroups uint32
	// The expert page array, one page per (mixture block, expert). Expert
	// page p is at ExpDataOff + p*ExpPageSize and holds that expert's sheet of
	// every bank in its block; a bank entry's offsets address expert 0's page
	// and expert x is x*ExpPageSize further on. Zero for a dense model.
	NExpPages   uint32
	ExpDataOff  uint64
	ExpPageSize uint64
}

// pageEntry is one block page's place in the file.
type pageEntry struct{ off, size uint64 }

// pageTableBytes is the bytes the page table of n pages takes.
func pageTableBytes(n uint32) uint64 { return uint64(n) * 16 }

// Fingerprint records what the conversion was tuned for.
//
// Containers are written where they run, so tuning to the machine is
// legitimate, but a copied file must produce a warning and a correct run.
// Compared on load, never enforced.
type Fingerprint struct {
	Host   string
	Device string
	VRAM   uint64
	// Writer identifies the build that produced this container: the module
	// version and the Go toolchain, from the embedded build info. Most of a
	// container's content is converter decisions (e.g. add_bos resolution) that
	// the layout version cannot catch, so a stale converter is otherwise
	// invisible.
	Writer string
}

// WriterID is the build identity Convert stamps into a container.
func WriterID() string {
	bi, ok := debug.ReadBuildInfo()
	if !ok {
		return "unknown"
	}
	rev, dirty := "", ""
	for _, s := range bi.Settings {
		switch s.Key {
		case "vcs.revision":
			if len(s.Value) > 12 {
				rev = s.Value[:12]
			} else {
				rev = s.Value
			}
		case "vcs.modified":
			if s.Value == "true" {
				dirty = "+dirty"
			}
		}
	}
	if rev == "" {
		rev = bi.Main.Version
	}
	return bi.GoVersion + " " + rev + dirty
}

// Entry is one tensor.
//
// Entry is one tensor, identified by three numbers: Role says what it is,
// Block which repeating unit (DenseBlock for none), and Index which expert
// for a per-expert role (-1 otherwise). Name is a diagnostics label.
//
// Lengths are derived, not stored: a quantised tensor's three spans come
// from kernels.PackedWords (held to PackWeights by TestPackedWordsMatchesPack),
// a verbatim one's from its dims and type. Unquantised tensors (norms, biases)
// are carried verbatim, since the container must be self-sufficient.
type Entry struct {
	Role Role
	// Block is the PAGE this tensor is read from, not the block that runs
	// it: several blocks may read one page (Config.WeightsOf). DenseBlock for
	// a tensor of no page.
	Block int32
	// Index is -1 but for a tensor a role holds several of, each named by
	// its place: a tap's rows (Model.RunTapFormats). An expert is NOT one
	// of these -- a mixture's experts are one tensor of three dimensions,
	// the bank, with the count in Dims[2] and Index -1.
	Index int32
	Type  Type
	NDim  uint8
	Dims  [4]uint64 // fastest-varying first: k = Dims[0], rows = Dims[1]
	QSOff uint64    // absolute, Align-aligned. The only span when verbatim.
	DOff  uint64
	SCOff uint64
	Name  string // diagnostics only
}

// Rows and K are ne1 and ne0, matching model.tensor.
func (e *Entry) Rows() int {
	if e.NDim < 2 {
		return 1
	}
	return int(e.Dims[1])
}
func (e *Entry) K() int { return int(e.Dims[0]) }

// The header is magic, version, then offsets:
//
//	0   8   magic "JITLLM\0\0"
//	8   4   version (u32)
//	12  4   reserved, zero
//	16  8   page size ... and so on to HeaderBytes
func (h *Header) encode(b []byte) {
	copy(b[0:8], Magic)
	le := binary.LittleEndian
	le.PutUint32(b[8:], Version)
	le.PutUint32(b[12:], 0)
	le.PutUint32(b[16:], h.NBlocks)
	le.PutUint32(b[20:], h.NTensors)
	le.PutUint64(b[24:], h.CfgOff)
	le.PutUint64(b[32:], h.CfgLen)
	le.PutUint64(b[40:], h.TabOff)
	le.PutUint64(b[48:], h.TabLen)
	le.PutUint64(b[56:], h.PagesOff)
	le.PutUint64(b[64:], h.DataOff)
	le.PutUint64(b[72:], h.DenseOff)
	le.PutUint64(b[80:], h.DenseLen)
	le.PutUint64(b[88:], h.FPOff)
	le.PutUint64(b[96:], h.FPLen)
	le.PutUint64(b[104:], h.VocOff)
	le.PutUint64(b[112:], h.VocLen)
	le.PutUint64(b[120:], h.Chunk)
	le.PutUint32(b[128:], h.StreamGroups)
	le.PutUint32(b[132:], h.NExpPages)
	le.PutUint64(b[136:], h.ExpDataOff)
	le.PutUint64(b[144:], h.ExpPageSize)
	clear(b[152:HeaderBytes])
}

// VersionError is a container of another version than this build reads.
// No migration reaches this version: a container of any other is made again
// from its source.
type VersionError struct {
	Have, Want uint32
}

func (e *VersionError) Error() string {
	return fmt.Sprintf("jlm: container is version %d and this build reads %d; "+
		"re-run `jitllm convert` on its source", e.Have, e.Want)
}

// decodeHeader reads and validates the header. A container is untrusted input
// (RULE 9), so every offset and length is checked against the file size
// before anything slices with it: a malformed container is an error, never a
// panic.
func decodeHeader(b []byte, size uint64, want uint32) (*Header, error) {
	if len(b) < HeaderBytes {
		return nil, fmt.Errorf("jlm: %d bytes is shorter than the %d-byte header", len(b), HeaderBytes)
	}
	if string(b[0:8]) != Magic {
		return nil, fmt.Errorf("jlm: not a jlm container (magic %q)", b[0:8])
	}
	if v := binary.LittleEndian.Uint32(b[8:]); v != want {
		return nil, &VersionError{Have: v, Want: want}
	}
	le := binary.LittleEndian
	h := &Header{
		NBlocks:      le.Uint32(b[16:]),
		NTensors:     le.Uint32(b[20:]),
		CfgOff:       le.Uint64(b[24:]),
		CfgLen:       le.Uint64(b[32:]),
		TabOff:       le.Uint64(b[40:]),
		TabLen:       le.Uint64(b[48:]),
		PagesOff:     le.Uint64(b[56:]),
		DataOff:      le.Uint64(b[64:]),
		DenseOff:     le.Uint64(b[72:]),
		DenseLen:     le.Uint64(b[80:]),
		FPOff:        le.Uint64(b[88:]),
		FPLen:        le.Uint64(b[96:]),
		VocOff:       le.Uint64(b[104:]),
		VocLen:       le.Uint64(b[112:]),
		Chunk:        le.Uint64(b[120:]),
		StreamGroups: le.Uint32(b[128:]),
		NExpPages:    le.Uint32(b[132:]),
		ExpDataOff:   le.Uint64(b[136:]),
		ExpPageSize:  le.Uint64(b[144:]),
	}
	if h.DataOff%Align != 0 {
		return nil, fmt.Errorf("jlm: data offset %d is not %d-aligned", h.DataOff, Align)
	}
	for _, s := range []decodeHeaderRow{
		{"config", h.CfgOff, h.CfgLen},
		{"vocab", h.VocOff, h.VocLen},
		{"table", h.TabOff, h.TabLen},
		{"page table", h.PagesOff, pageTableBytes(h.NBlocks)},
		{"dense", h.DenseOff, h.DenseLen},
		{"fingerprint", h.FPOff, h.FPLen},
	} {
		if s.off > size || s.len > size || s.off+s.len > size {
			return nil, fmt.Errorf("jlm: %s span [%d,%d) runs past the %d-byte file", s.name, s.off, s.off+s.len, size)
		}
	}
	if n := uint64(h.NExpPages); n != 0 {
		ps, off := h.ExpPageSize, h.ExpDataOff
		if ps == 0 || ps%Align != 0 || off%Align != 0 {
			return nil, fmt.Errorf("jlm: expert pages of %d at %d are not %d-aligned", ps, off, Align)
		}
		if ps > (^uint64(0))/n {
			return nil, fmt.Errorf("jlm: %d expert pages of %d bytes overflows", n, ps)
		}
		if end := off + n*ps; end > size || end < off {
			return nil, fmt.Errorf("jlm: %d expert pages of %d from %d run past the %d-byte file", n, ps, off, size)
		}
	}
	return h, nil
}

// decodePages reads the page table and holds every page to the file: each
// Align-aligned, inside the file, and none past the chunk's ceiling. Refused
// rather than repaired: a chunk that is not a power of two of at least Align
// makes unaligned reads, which O_DIRECT answers with EINVAL. The ceiling is
// the largest page, a block's or an expert's.
func decodePages(b []byte, h *Header, size uint64) ([]pageEntry, error) {
	le := binary.LittleEndian
	pages := make([]pageEntry, h.NBlocks)
	largest := h.ExpPageSize
	for i := range pages {
		p := pageEntry{off: le.Uint64(b[16*i:]), size: le.Uint64(b[16*i+8:])}
		if p.size == 0 || p.size%Align != 0 || p.off%Align != 0 {
			return nil, fmt.Errorf("jlm: block page %d of %d at %d is not %d-aligned", i, p.size, p.off, Align)
		}
		if end := p.off + p.size; end > size || end < p.off {
			return nil, fmt.Errorf("jlm: block page %d of %d from %d runs past the %d-byte file", i, p.size, p.off, size)
		}
		pages[i] = p
		largest = max(largest, p.size)
	}
	if largest == 0 {
		largest = Align
	}
	if h.Chunk < Align || h.Chunk&(h.Chunk-1) != 0 || h.Chunk > largest {
		return nil, fmt.Errorf("jlm: chunk %d is not a power of two in [%d, %d]", h.Chunk, Align, largest)
	}
	return pages, nil
}

type decodeHeaderRow struct {
	name     string
	off, len uint64
}

// alignUp rounds n up to the next multiple of Align.
func alignUp(n uint64) uint64 { return (n + Align - 1) &^ uint64(Align-1) }
