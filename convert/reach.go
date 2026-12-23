package convert

import (
	"path"
	"slices"
	"sort"
	"strings"
)

// Format symmetry: a graph converts from a GGUF and from safetensors alike.
//
// Which format a checkpoint ships in is the publisher's choice, not a property
// of the model, so it must not decide what jitllm can run. A graph only one
// format reaches is a defect unless no source of those models exists in the
// other, and the library file says which it is (mjSymmetry), beside the lists
// it says it with. ReadReach is what the gate reads
// (srcgate.TestEveryGraphConvertsFromBothFormats).

// GraphReach is one graph the library states and what reaches it: the GGUF
// architectures and the safetensors classes that convert to it, and, where a
// side is empty, what the file states about it.
type GraphReach struct {
	// Graph is the library file's name, as GraphOf names it.
	Graph string
	// Architectures is every GGUF architecture whose graph this is, Classes
	// every safetensors class's.
	Architectures, Classes []string
	// GGUFAbsent and ClassAbsent are the file's statement for a side, nil
	// where it states none.
	GGUFAbsent, ClassAbsent *Absence
	// Fragment is a graph no name reaches on its own, used by another file's
	// blocks (mjUse); symmetry is its users'.
	Fragment bool
}

// Absence is what a file states about a format that reaches none of its
// graph: Via names the library file whose graph the same checkpoints reach
// from that format, Unpublished says no source of them exists in it, and
// Owed names the statement the side is still missing. Exactly one is set.
type Absence struct {
	Via, Unpublished string
	Owed             *Owed
}

// Owed is an absence that is not resolved: the names a source of these models
// carries in that format, and what stating them needs.
type Owed struct {
	Names []string
	Needs string
}

// ReadReach is every graph the library states with what reaches it, by graph
// name, from one read of the library.
func ReadReach() ([]GraphReach, error) {
	files, err := libraryFiles()
	if err != nil {
		return nil, err
	}
	lists, err := ReadLists()
	if err != nil {
		return nil, err
	}
	used := map[string]bool{}
	for _, mj := range files {
		if mj.Graph == nil {
			continue
		}
		for _, u := range mj.Graph.Use {
			used[u.Graph] = true
		}
	}
	var out []GraphReach
	for _, mj := range files {
		if mj.Graph == nil {
			continue
		}
		r := GraphReach{Graph: strings.TrimSuffix(path.Base(mj.name), ".json")}
		if mj.Symmetry != nil {
			r.GGUFAbsent, r.ClassAbsent = absence(mj.Symmetry.GGUF), absence(mj.Symmetry.Classes)
		}
		out = append(out, r)
	}
	at := map[string]int{}
	for i := range out {
		at[out[i].Graph] = i
	}
	for _, a := range lists.Architectures {
		if i, ok := at[lists.Graphs[a]]; ok {
			out[i].Architectures = append(out[i].Architectures, a)
		}
	}
	for _, c := range lists.Classes {
		if i, ok := at[lists.Graphs[c]]; ok {
			out[i].Classes = append(out[i].Classes, c)
		}
	}
	for i := range out {
		slices.Sort(out[i].Architectures)
		slices.Sort(out[i].Classes)
		out[i].Fragment = used[out[i].Graph] && len(out[i].Architectures) == 0 && len(out[i].Classes) == 0
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Graph < out[j].Graph })
	return out, nil
}

func absence(a *mjAbsent) *Absence {
	if a == nil {
		return nil
	}
	out := &Absence{Via: a.Via, Unpublished: a.Unpublished}
	if a.Owed != nil {
		out.Owed = &Owed{Names: slices.Clone(a.Owed.Names), Needs: a.Owed.Needs}
	}
	return out
}
