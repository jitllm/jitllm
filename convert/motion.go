package convert

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"github.com/jitllm/jitllm/convert/safetensors"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/tok/jinja"
)

// WithMotion adds a motion denoiser's checkpoint as a tower of the model
// being converted, whose text model encodes its prompts: dir holds the
// checkpoint's config.yaml, model.safetensors and stats, and
// projectors.json's "motion" entries state what each family's reads.
func WithMotion(dir string) Option {
	return func(o *options) { o.motion = dir }
}

// IsMotion reports whether dir is a motion checkpoint: a directory
// holding a config.yaml beside a model.safetensors.
func IsMotion(dir string) bool {
	for _, f := range []string{"config.yaml", "model.safetensors"} {
		if fi, err := os.Stat(filepath.Join(dir, f)); err != nil || !fi.Mode().IsRegular() {
			return false
		}
	}
	return true
}

// motionStates is a motion denoiser family's statement: the config its
// checkpoint's config.yaml names by Target, what that config must hold, the
// record's geometry, the skeletons it is trained on by the config's name
// for them (Skeleton), its tensors, the tables the converter computes, and
// its tower. Prompt is the template the caller's text is rendered through,
// as text, before the text model encodes it: the publisher's preprocessing
// of a prompt, kept as the container's template named StepPromptTemplate.
type motionStates struct {
	Describe  string                    `json:"describe"`
	Target    string                    `json:"target"`
	Prompt    string                    `json:"prompt"`
	Require   []mjRequire               `json:"require"`
	Skeleton  string                    `json:"skeleton"`
	Skeletons map[string]motionSkeleton `json:"skeletons"`
	Geometry  map[string]string         `json:"geometry"`
	Tensors   []motionTensor            `json:"tensors"`
	Tables    []motionTable             `json:"tables"`
	Statement *mjTower                  `json:"tower"`
}

// motionSkeleton is a skeleton's joints: each one's parent (-1 for the
// root) and its rest position, the publisher's neutral joints.
type motionSkeleton struct {
	Parents []int        `json:"parents"`
	Neutral [][3]float64 `json:"neutral"`
	Root    int          `json:"root"`
}

// motionTensor is a checkpoint tensor and where it goes: whole to Role, or
// in pieces of its Rows (a vector's elements) or its Cols, each a role, its
// range [from, to) and optionally its block, a piece of no role left out
// for the reason Drop states. Each, where set,
// is a count: the entry stands for each i below it, Name's {i} the index.
// Block is the tower block the tensor is stored at, none for the dense
// region.
type motionTensor struct {
	Each  string     `json:"each"`
	Name  string     `json:"name"`
	Role  string     `json:"role"`
	Block string     `json:"block"`
	Rows  [][]string `json:"rows"`
	Cols  [][]string `json:"cols"`
	Drop  string     `json:"drop"`
}

// motionTable is a table the converter computes, by its kind: sinusoids
// (Rows positions of Width sinusoids, the publisher's PositionalEncoding),
// schedule (one, then the base schedule's cumulative alphas), stats (the
// stats Files hold end to end, the mean to Role and the std with its
// epsilon to Role2; Inverse their negation and reciprocal, which normalise
// as a shift and a scale), bones (each joint's rest offset from its parent,
// laid out for a rotation's three rows) and eye (a 3x3 identity).
type motionTable struct {
	Kind    string   `json:"kind"`
	Role    string   `json:"role"`
	Role2   string   `json:"role2"`
	Block   string   `json:"block"`
	Rows    string   `json:"rows"`
	Width   string   `json:"width"`
	Files   []string `json:"files"`
	Eps     string   `json:"eps"`
	Inverse bool     `json:"inverse"`
}

// motionFields is where each geometry field of a motion statement lands.
func motionFields(m *denoiser) map[string]*uint32 {
	return map[string]*uint32{"layers": &m.NLayer, "embd": &m.NEmbd, "heads": &m.NHead, "ffn": &m.NFFN,
		"text_width": &m.TextWidth, "text_rows": &m.TextRows, "dim": &m.Dim, "root_dim": &m.RootDim, "local_dim": &m.LocalDim,
		"fps": &m.FPS, "max_frames": &m.MaxFrames, "steps": &m.Steps, "default_steps": &m.DefaultSteps,
		"windows": &m.Windows, "free_windows": &m.FreeWindows}
}

// libraryMotion is the motion statement whose target is target, and its
// name.
func libraryMotion(target string) (*motionStates, string, error) {
	var lib projectorFile
	if err := json.Unmarshal(projectorsJSON, &lib); err != nil {
		return nil, "", fmt.Errorf("convert: projectors.json: %w", err)
	}
	for _, name := range slices.Sorted(maps.Keys(lib.Motion)) {
		st := lib.Motion[name]
		if st.Target != target {
			continue
		}
		if st.Statement == nil {
			return nil, "", fmt.Errorf("convert: projectors.json: motion %s states no tower", name)
		}
		kinds, err := towerSteps()
		if err != nil {
			return nil, "", err
		}
		if err := st.Statement.check(kinds); err != nil {
			return nil, "", fmt.Errorf("convert: projectors.json: motion %s: %w", name, err)
		}
		return st, name, nil
	}
	return nil, "", fmt.Errorf("convert: a motion checkpoint of %q, which projectors.json states no motion denoiser for: %w", target, ErrUnstated)
}

// attachMotion states the motion denoiser in dir as a tower of s: its
// blocks after s's tower's and audio's in the tower's page array.
func attachMotion(s *source, dir string, taken map[string]bool) error {
	src, err := readYAML(filepath.Join(dir, "config.yaml"))
	if err != nil {
		return err
	}
	target, _ := src.AsDict().Get("_target_")
	if !target.IsString() {
		return fmt.Errorf("convert: %s: config.yaml names no _target_", dir)
	}
	st, name, err := libraryMotion(target.AsString())
	if err != nil {
		return err
	}
	by := "projectors.json: motion " + name
	vars := map[string]jinja.Value{"src": src}
	for _, r := range st.Require {
		v, err := libraryEval(by, "require", r.That, vars)
		if err != nil {
			return err
		}
		if !v.IsTruthy() {
			return fmt.Errorf("convert: %s: the motion denoiser %s", dir, r.Else)
		}
	}
	skelName, err := libraryEval(by, "skeleton", st.Skeleton, vars)
	if err != nil {
		return err
	}
	if !skelName.IsString() {
		return fmt.Errorf("convert: %s: %s names its skeleton as %s, not a name", dir, by, skelName.String())
	}
	sk, ok := st.Skeletons[skelName.AsString()]
	if !ok || len(sk.Parents) == 0 || len(sk.Neutral) != len(sk.Parents) || sk.Root < 0 || sk.Root >= len(sk.Parents) {
		return fmt.Errorf("convert: %s: the skeleton %s, which %s states none of: %w", dir, skelName.AsString(), by, ErrUnstated)
	}
	m := &denoiser{RowParts: uint32(len(sk.Parents))}
	vars["joints"] = jinja.NewInt(int64(len(sk.Parents)))
	if err := motionGeometry(by, st, m, vars); err != nil {
		return err
	}
	depth := 0
	for j, p := range sk.Parents {
		if j == sk.Root {
			if p != -1 {
				return fmt.Errorf("convert: %s: the root joint %d has a parent", by, j)
			}
			m.Parents = append(m.Parents, int32(j))
			continue
		}
		if p < 0 || p >= j {
			return fmt.Errorf("convert: %s: joint %d's parent is %d, not a joint before it", by, j, p)
		}
		m.Parents = append(m.Parents, int32(p))
		n := 0
		for k := j; k != sk.Root; k = sk.Parents[k] {
			n++
		}
		depth = max(depth, n)
	}
	geom := motionGeom(m, depth, sk.Root)
	num := func(what, expr string) (int, error) {
		v, err := libraryEval(by, what, expr, map[string]jinja.Value{"v": geom})
		if err != nil {
			return 0, err
		}
		if !v.IsInt() {
			return 0, fmt.Errorf("convert: %s: %s is %s, not a count", by, what, v.String())
		}
		n := v.AsInt()
		if n < 0 || n > math.MaxInt32 {
			return 0, fmt.Errorf("convert: %s: %s is %s, not a count", by, what, v.String())
		}
		return int(n), nil
	}
	blockOf := func(expr string) (int32, error) {
		if expr == "" {
			return jlm.DenseBlock, nil
		}
		b, err := num("block", expr)
		return int32(b), err
	}
	roles := rolesByName()
	roleOf := func(n string) (jlm.Role, error) {
		r, ok := roles[n]
		if !ok || !r.InRun() {
			return 0, fmt.Errorf("convert: %s names %q, which is no motion role", by, n)
		}
		return r, nil
	}
	ts, err := motionTensors(dir, by, st, roleOf, blockOf, num)
	if err != nil {
		return err
	}
	tabs, err := motionTables(dir, by, st, m, sk, roleOf, blockOf, num)
	if err != nil {
		return err
	}
	ts = append(ts, tabs...)
	// A denoiser's blocks are the other blocks' inventory, like a picture's
	// and a clip's: which inventory binds a tensor is what runs it.
	for i := range ts {
		ts[i].Owner = jlm.OwnerOther
	}
	took, tookDone := towerTakes(taken, name)
	m.Graphs = &jlm.BlockGraphs{}
	if m.Statement, err = st.Statement.stateOf("convert/projectors.json", newSource(&jlm.Source{Tensors: ts}), m.Graphs, Projector{Name: name}, geom, src, took, true, motionRunConfig(m), 0); err != nil {
		return fmt.Errorf("convert: the motion denoiser: %w", err)
	}
	tookDone()
	if s.front == nil {
		s.front = &vision{}
	}
	base := int32(s.front.NLayer)
	if a := s.front.Audio; a != nil {
		base += int32(a.NLayer)
	}
	for i := range ts {
		if ts[i].Block != jlm.DenseBlock {
			ts[i].Block += base
		}
	}
	// What a request may name and what its buffers are sized by go on the
	// run's own statement, so a reader asks the run (jlm.Statement.Asks).
	if m.Statement != nil {
		m.Statement.CondWidth, m.Statement.CondRows, m.Statement.RowParts = m.TextWidth, m.TextRows, m.RowParts
		m.Statement.Asks = &jlm.Asks{Steps: m.Steps, DefaultSteps: m.DefaultSteps,
			Guidance: m.CFG, Windows: m.Windows, FreeWindows: m.FreeWindows}
	}
	if err := m.Valid(); err != nil {
		return fmt.Errorf("convert: the motion denoiser: %w", err)
	}
	if st.Prompt == "" {
		return fmt.Errorf("convert: %s states no prompt template: %w", by, ErrUnstated)
	}
	if _, err := jinja.Compile(st.Prompt); err != nil {
		return fmt.Errorf("convert: %s: the prompt template: %w", by, err)
	}
	if s.Vocab == nil {
		return fmt.Errorf("convert: %s: the text model carries no tokenizer to read the motion's prompts", dir)
	}
	withTemplate(s.Vocab, jlm.StepPromptTemplate, st.Prompt)
	s.front.Motion = m
	s.Tensors = append(s.Tensors, ts...)
	return nil
}

// motionGeometry is st's geometry for the config vars hold, into m.
func motionGeometry(by string, st *motionStates, m *denoiser, vars map[string]jinja.Value) error {
	fields := motionFields(m)
	for _, k := range slices.Sorted(maps.Keys(st.Geometry)) {
		v, err := libraryEval(by, k, st.Geometry[k], vars)
		if err != nil {
			return err
		}
		var f float64
		switch {
		case v.IsInt():
			f = float64(v.AsInt())
		case v.IsFloat():
			f = v.AsFloat()
		default:
			return fmt.Errorf("convert: %s: %s is not a number", by, k)
		}
		switch k {
		case "eps":
			m.Eps = float32(f)
			continue
		case "cfg_text":
			m.CFG[0] = float32(f)
			continue
		case "cfg_constraint":
			m.CFG[1] = float32(f)
			continue
		}
		to, ok := fields[k]
		if !ok {
			return fmt.Errorf("convert: %s: %q is no motion geometry field", by, k)
		}
		if f < 0 || f > math.MaxUint32 || f != math.Trunc(f) {
			return fmt.Errorf("convert: %s: %s is %v, not a count", by, k, f)
		}
		n := int64(f)
		if v.IsInt() {
			n = v.AsInt()
		}
		if n < 0 || n > math.MaxUint32 {
			return fmt.Errorf("convert: %s: %s is %v, not a count", by, k, f)
		}
		*to = uint32(n)
	}
	return nil
}

// motionGeom is what a motion statement's expressions read as v: the
// record's geometry, the joints' parents, the skeleton's depth and its root.
func motionGeom(m *denoiser, depth, root int) jinja.Value {
	geom := jinja.NewDict()
	for k, x := range motionFields(m) {
		geom.AsDict().Set(k, jinja.NewInt(int64(*x)))
	}
	geom.AsDict().Set("joints", jinja.NewInt(int64(m.RowParts)))
	geom.AsDict().Set("depth", jinja.NewInt(int64(depth)))
	geom.AsDict().Set("root", jinja.NewInt(int64(root)))
	geom.AsDict().Set("eps", jinja.NewFloat(float64(m.Eps)))
	ps := make([]jinja.Value, len(m.Parents))
	for j, p := range m.Parents {
		ps[j] = jinja.NewInt(int64(p))
	}
	geom.AsDict().Set("parents", jinja.NewList(ps))
	return geom
}

// motionTensors is the checkpoint's tensors as st places them, each F32,
// every tensor of the checkpoint placed or refused.
func motionTensors(dir, by string, st *motionStates, roleOf func(string) (jlm.Role, error), blockOf func(string) (int32, error),
	num func(string, string) (int, error)) ([]jlm.Tensor, error) {
	f, err := safetensors.Open(filepath.Join(dir, "model.safetensors"))
	if err != nil {
		return nil, err
	}
	defer f.Close()
	used := map[string]bool{}
	var out []jlm.Tensor
	place := func(e motionTensor, name string) error {
		t, ok := f.Get(name)
		if !ok {
			return fmt.Errorf("convert: %s: the checkpoint has no %s", dir, name)
		}
		if used[name] {
			return fmt.Errorf("convert: %s: %s places %s twice", dir, by, name)
		}
		used[name] = true
		typ, err := hfTypeOf(t.DType)
		if err != nil {
			return err
		}
		raw, err := f.ReadTensor(t)
		if err != nil {
			return err
		}
		vals, err := floatsOf(typ, raw, int(t.Elems()))
		if err != nil {
			return fmt.Errorf("convert: %s: %w", name, err)
		}
		rows, cols := int(t.Elems()), 1
		if len(t.Shape) == 2 {
			rows, cols = int(t.Shape[0]), int(t.Shape[1])
		} else if len(t.Shape) != 1 {
			return fmt.Errorf("convert: %s: %s is %d-dimensional", dir, name, len(t.Shape))
		}
		block, err := blockOf(e.Block)
		if err != nil {
			return err
		}
		put := func(role, at string, vals []float32, k, n int) error {
			r, err := roleOf(role)
			if err != nil {
				return err
			}
			b := block
			if at != "" {
				if b, err = blockOf(at); err != nil {
					return err
				}
			}
			var e jlm.Tensor
			e.Role, e.Block, e.Index, e.Name = r, b, -1, name
			if len(t.Shape) == 1 {
				setF32Dims(&e, vals, uint64(len(vals)))
			} else {
				setF32Dims(&e, vals, uint64(k), uint64(n))
			}
			out = append(out, e)
			return nil
		}
		pieces := func(ps [][]string, n int) ([][2]int, error) {
			var at [][2]int
			next := 0
			for _, p := range ps {
				if len(p) != 3 && len(p) != 4 {
					return nil, fmt.Errorf("convert: %s: a piece of %s states %d fields", by, name, len(p))
				}
				lo, err := num("from", p[1])
				if err != nil {
					return nil, err
				}
				hi, err := num("to", p[2])
				if err != nil {
					return nil, err
				}
				if lo != next || hi <= lo || hi > n {
					return nil, fmt.Errorf("convert: %s: %s's pieces [%d, %d) do not tile its %d", by, name, lo, hi, n)
				}
				if p[0] == "" && e.Drop == "" {
					return nil, fmt.Errorf("convert: %s: %s leaves a piece of %s out and states no reason", dir, by, name)
				}
				at, next = append(at, [2]int{lo, hi}), hi
			}
			if next != n {
				return nil, fmt.Errorf("convert: %s: %s's pieces cover %d of its %d", by, name, next, n)
			}
			return at, nil
		}
		switch {
		case len(e.Rows) > 0:
			at, err := pieces(e.Rows, rows)
			if err != nil {
				return err
			}
			for i, p := range e.Rows {
				if p[0] != "" {
					if err := put(p[0], pieceBlock(p), vals[at[i][0]*cols:at[i][1]*cols], cols, at[i][1]-at[i][0]); err != nil {
						return err
					}
				}
			}
		case len(e.Cols) > 0:
			at, err := pieces(e.Cols, cols)
			if err != nil {
				return err
			}
			for i, p := range e.Cols {
				if p[0] == "" {
					continue
				}
				w := at[i][1] - at[i][0]
				part := make([]float32, rows*w)
				for r := range rows {
					copy(part[r*w:], vals[r*cols+at[i][0]:r*cols+at[i][1]])
				}
				if err := put(p[0], pieceBlock(p), part, w, rows); err != nil {
					return err
				}
			}
		default:
			return put(e.Role, "", vals, cols, rows)
		}
		return nil
	}
	for _, e := range st.Tensors {
		if e.Each == "" {
			if err := place(e, e.Name); err != nil {
				return nil, err
			}
			continue
		}
		n, err := num("each", e.Each)
		if err != nil {
			return nil, err
		}
		for i := range n {
			x := e
			x.Block = strings.ReplaceAll(e.Block, "{i}", strconv.Itoa(i))
			x.Rows, x.Cols = eachPieces(e.Rows, i), eachPieces(e.Cols, i)
			if err := place(x, strings.ReplaceAll(e.Name, "{i}", strconv.Itoa(i))); err != nil {
				return nil, err
			}
		}
	}
	for _, t := range f.Tensors {
		if !used[t.Name] {
			return nil, fmt.Errorf("convert: %s: tensor %q has no place in %s; "+
				"a tensor dropped at conversion is a model that loads and is wrong, so this is a refusal", dir, t.Name, by)
		}
	}
	return out, nil
}

// pieceBlock is a piece's block, "" for its tensor's.
func pieceBlock(p []string) string {
	if len(p) == 4 {
		return p[3]
	}
	return ""
}

// eachPieces is ps with each block's {i} the index i.
func eachPieces(ps [][]string, i int) [][]string {
	out := make([][]string, len(ps))
	for k, p := range ps {
		out[k] = slices.Clone(p)
		if len(p) == 4 {
			out[k][3] = strings.ReplaceAll(p[3], "{i}", strconv.Itoa(i))
		}
	}
	return out
}

// motionTables is the tables st computes.
func motionTables(dir, by string, st *motionStates, m *denoiser, sk motionSkeleton, roleOf func(string) (jlm.Role, error),
	blockOf func(string) (int32, error), num func(string, string) (int, error)) ([]jlm.Tensor, error) {
	var out []jlm.Tensor
	put := func(t motionTable, role string, vals []float32, k, rows int) error {
		r, err := roleOf(role)
		if err != nil {
			return err
		}
		b, err := blockOf(t.Block)
		if err != nil {
			return err
		}
		e := jlm.Tensor{Role: r, Block: b, Index: -1, Name: role}
		if rows > 1 {
			setF32Dims(&e, vals, uint64(k), uint64(rows))
		} else {
			setF32Dims(&e, vals, uint64(k))
		}
		out = append(out, e)
		return nil
	}
	for _, t := range st.Tables {
		switch t.Kind {
		case "sinusoids":
			rows, err := num("rows", t.Rows)
			if err != nil {
				return nil, err
			}
			d, err := num("width", t.Width)
			if err != nil {
				return nil, err
			}
			if err := put(t, t.Role, sinusoids(rows, d), d, rows); err != nil {
				return nil, err
			}
		case "schedule":
			n, err := num("rows", t.Rows)
			if err != nil {
				return nil, err
			}
			if err := put(t, t.Role, cosineSchedule(n), 1, n+1); err != nil {
				return nil, err
			}
		case "stats":
			eps, err := strconv.ParseFloat(t.Eps, 64)
			if err != nil {
				return nil, fmt.Errorf("convert: %s: a stats epsilon of %q", by, t.Eps)
			}
			var mean, std []float32
			for _, f := range t.Files {
				mu, err := readNpy(filepath.Join(dir, f, "mean.npy"))
				if err != nil {
					return nil, err
				}
				sd, err := readNpy(filepath.Join(dir, f, "std.npy"))
				if err != nil {
					return nil, err
				}
				if len(mu) != len(sd) {
					return nil, fmt.Errorf("convert: %s: %s's mean is %d wide and its std %d", dir, f, len(mu), len(sd))
				}
				for i := range mu {
					s := float32(math.Sqrt(sd[i]*sd[i] + eps))
					mean, std = append(mean, float32(mu[i])), append(std, s)
					if t.Inverse {
						mean[len(mean)-1], std[len(std)-1] = -float32(mu[i]), float32(1/float64(s))
					}
				}
			}
			if err := put(t, t.Role, mean, len(mean), 1); err != nil {
				return nil, err
			}
			if err := put(t, t.Role2, std, len(std), 1); err != nil {
				return nil, err
			}
		case "bones":
			J := len(sk.Parents)
			n := make([][3]float32, J)
			for j := range J {
				for a := range 3 {
					n[j][a] = float32(sk.Neutral[j][a]) - float32(sk.Neutral[sk.Root][a])
				}
			}
			bones := make([]float32, 9*J)
			for j := range J {
				if j == sk.Root {
					continue
				}
				for a := range 3 {
					for k := range 3 {
						bones[9*j+3*a+k] = n[j][k] - n[sk.Parents[j]][k]
					}
				}
			}
			if err := put(t, t.Role, bones, 9*J, 1); err != nil {
				return nil, err
			}
		case "eye":
			if err := put(t, t.Role, []float32{1, 0, 0, 0, 1, 0, 0, 0, 1}, 9, 1); err != nil {
				return nil, err
			}
		default:
			return nil, fmt.Errorf("convert: %s: a table of kind %q", by, t.Kind)
		}
	}
	return out, nil
}

// sinusoids is the publisher's positional table, f32 as torch computes it:
// row p's element 2i sin(p*div_i) and 2i+1 cos(p*div_i), div_i =
// 10000^(-2i/d).
func sinusoids(rows, d int) []float32 {
	out := make([]float32, rows*d)
	for i := 0; 2*i < d; i++ {
		div := float32(math.Pow(10000, float64(-float32(2*i)/float32(d))))
		for p := range rows {
			a := float64(float32(p) * div)
			out[p*d+2*i] = float32(math.Sin(a))
			if 2*i+1 < d {
				out[p*d+2*i+1] = float32(math.Cos(a))
			}
		}
	}
	return out
}

// cosineSchedule is one, then the cumulative alphas of an n-step cosine
// schedule as the publisher computes them: each beta in float64, capped at
// 0.999, stored as f32, the product of their complements in f32.
func cosineSchedule(n int) []float32 {
	bar := func(t float64) float64 {
		c := math.Cos((t + 0.008) / 1.008 * math.Pi / 2)
		return c * c
	}
	out := make([]float32, n+1)
	out[0] = 1
	acc := float32(1)
	for i := range n {
		beta := float32(min(1-bar(float64(i+1)/float64(n))/bar(float64(i)/float64(n)), 0.999))
		acc *= 1 - beta
		out[i+1] = acc
	}
	return out
}

// readNpy is a one-dimensional little-endian float64 or float32 .npy
// file's values.
func readNpy(path string) ([]float64, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if len(b) < 10 || string(b[1:6]) != "NUMPY" {
		return nil, fmt.Errorf("convert: %s is not a .npy file", path)
	}
	hl, off := int(binary.LittleEndian.Uint16(b[8:10])), 10
	if b[6] >= 2 {
		if len(b) < 12 {
			return nil, fmt.Errorf("convert: %s: a truncated header", path)
		}
		hl, off = int(binary.LittleEndian.Uint32(b[8:12])), 12
	}
	if off+hl > len(b) {
		return nil, fmt.Errorf("convert: %s: a header past the file", path)
	}
	h := string(b[off : off+hl])
	data := b[off+hl:]
	size := 0
	switch {
	case strings.Contains(h, "'descr': '<f8'"):
		size = 8
	case strings.Contains(h, "'descr': '<f4'"):
		size = 4
	}
	if size == 0 || !strings.Contains(h, "'fortran_order': False") || len(data)%size != 0 {
		return nil, fmt.Errorf("convert: %s: %q is not a C-ordered little-endian float array", path, h)
	}
	i := strings.Index(h, "'shape': (")
	if i < 0 {
		return nil, fmt.Errorf("convert: %s states no shape", path)
	}
	dims := strings.Split(strings.TrimSpace(strings.SplitN(h[i+len("'shape': ("):], ")", 2)[0]), ",")
	n := 1
	for _, d := range dims {
		if d = strings.TrimSpace(d); d == "" {
			continue
		}
		k, err := strconv.Atoi(d)
		if err != nil || k < 0 {
			return nil, fmt.Errorf("convert: %s: a shape of %q", path, h)
		}
		n *= k
	}
	if n*size != len(data) {
		return nil, fmt.Errorf("convert: %s: %d values in %d bytes", path, n, len(data))
	}
	out := make([]float64, n)
	for k := range out {
		if size == 8 {
			out[k] = math.Float64frombits(binary.LittleEndian.Uint64(data[8*k:]))
		} else {
			out[k] = float64(math.Float32frombits(binary.LittleEndian.Uint32(data[4*k:])))
		}
	}
	return out, nil
}

// readYAML is a configuration file in the block subset of YAML a
// checkpoint's config.yaml is written in -- nested mappings by indentation,
// lists of scalars by dashes, scalars plain or quoted -- as a dict: a
// number an int or a float, true and false booleans, null and ~ none, and
// every other scalar its text.
func readYAML(path string) (jinja.Value, error) {
	f, err := os.Open(path)
	if err != nil {
		return jinja.Undefined(), err
	}
	defer f.Close()
	type frame struct {
		indent int
		dict   jinja.Value
		key    string
		list   []jinja.Value
	}
	root := jinja.NewDict()
	stack := []*frame{{indent: -1, dict: root}}
	sc := bufio.NewScanner(f)
	line := 0
	flush := func(fr *frame) {
		if fr.list != nil && fr.key != "" {
			fr.dict.AsDict().Set(fr.key, jinja.NewList(fr.list))
		}
		fr.list = nil
	}
	for sc.Scan() {
		line++
		raw := sc.Text()
		if i := strings.Index(raw, " #"); i >= 0 {
			raw = raw[:i]
		}
		text := strings.TrimSpace(raw)
		if text == "" || strings.HasPrefix(text, "#") {
			continue
		}
		indent := len(raw) - len(strings.TrimLeft(raw, " "))
		for len(stack) > 1 && indent <= stack[len(stack)-1].indent {
			flush(stack[len(stack)-1])
			stack = stack[:len(stack)-1]
		}
		top := stack[len(stack)-1]
		if item, ok := strings.CutPrefix(text, "- "); ok || text == "-" {
			if top.key == "" && len(stack) > 1 && top.dict.AsDict().Len() == 0 {
				stack = stack[:len(stack)-1]
				top = stack[len(stack)-1]
			}
			if top.key == "" {
				return jinja.Undefined(), fmt.Errorf("convert: %s:%d: a list item under no key", path, line)
			}
			top.list = append(top.list, yamlScalar(item))
			continue
		}
		k, v, ok := strings.Cut(text, ":")
		if !ok {
			return jinja.Undefined(), fmt.Errorf("convert: %s:%d: %q is no key", path, line, text)
		}
		k, v = strings.TrimSpace(k), strings.TrimSpace(v)
		flush(top)
		if v != "" {
			top.dict.AsDict().Set(k, yamlScalar(v))
			top.key = ""
			continue
		}
		// A key with nothing after it opens a mapping or a list, as the
		// next line says.
		child := jinja.NewDict()
		top.dict.AsDict().Set(k, child)
		top.key = k
		stack = append(stack, &frame{indent: indent, dict: child})
	}
	if err := sc.Err(); err != nil {
		return jinja.Undefined(), err
	}
	for i := len(stack) - 1; i >= 0; i-- {
		flush(stack[i])
	}
	return root, nil
}

// yamlScalar is a YAML scalar's value.
func yamlScalar(s string) jinja.Value {
	s = strings.TrimSpace(s)
	if len(s) >= 2 && (s[0] == '"' && s[len(s)-1] == '"' || s[0] == '\'' && s[len(s)-1] == '\'') {
		return jinja.NewString(s[1 : len(s)-1])
	}
	switch s {
	case "true", "True":
		return jinja.NewBool(true)
	case "false", "False":
		return jinja.NewBool(false)
	case "null", "~":
		return jinja.None()
	}
	if i, err := strconv.ParseInt(s, 10, 64); err == nil {
		return jinja.NewInt(i)
	}
	if f, err := strconv.ParseFloat(s, 64); err == nil {
		return jinja.NewFloat(f)
	}
	return jinja.NewString(s)
}

// motionRunConfig is the block facts a denoiser's graphs are built over: its
// blocks' width, heads and epsilon, as runConfig is a picture tower's. Every
// row of a step reads every other, so its blocks are no token's.
func motionRunConfig(m *denoiser) *jlm.Config {
	heads := m.NHead
	if heads == 0 {
		heads = 1
	}
	return &jlm.Config{NLayer: m.NLayer, NEmbd: m.NEmbd, NHead: m.NHead, NKVHead: m.NHead,
		HeadDim: m.NEmbd / heads, NFFN: m.NFFN, RMSEps: m.Eps, Flags: jlm.FlagNonCausal}
}
