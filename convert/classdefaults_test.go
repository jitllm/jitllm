package convert

import (
	"encoding/json"
	"fmt"
	"os"
	"reflect"
	"slices"
	"sort"
	"strings"
	"testing"
	"testing/fstest"
)

// classDefaults is scripts/genclassdefaults.py's record of each stated class's
// OWN config defaults: `cls.config_class()` with no arguments, as a dict.
type classDefaults struct {
	Version  string                    `json:"version"`
	Classes  map[string]map[string]any `json:"classes"`
	NoConfig []string                  `json:"no_config_class"`
}

func readClassDefaults(t *testing.T) *classDefaults {
	t.Helper()
	b, err := os.ReadFile("testdata/classdefaults.json")
	if err != nil {
		t.Fatalf("%v -- regenerate with scripts/genclassdefaults.py", err)
	}
	var cd classDefaults
	if err := json.Unmarshal(b, &cd); err != nil {
		t.Fatal(err)
	}
	if len(cd.Classes) == 0 {
		t.Fatal("no class recorded -- this gate would prove nothing")
	}
	return &cd
}

// defaultsDiffer names each (class, config key) where a library file's own
// default is deliberately NOT the class's, with why. It is the exemption list
// for the gate below -- and it is here, in Go, only because it is a statement
// about a TEST's data file rather than about a model: `config.defaults` means
// "what the class's dataclass says", so declaring a different number there
// would be a lie about the class and would silence this gate by agreeing with
// itself.
func defaultsDiffer() map[string]string {
	return map[string]string{
		// Every published DeepSeek V3 release (V3, V3.1, R1) STATES
		// num_nextn_predict_layers: 1, so the default is unreachable from a
		// real checkpoint -- and the reference converter reads the key as
		// `.get("num_nextn_predict_layers", 0)` for its block count and writes
		// the GGUF key only when the config states one. Reading the class's 1
		// would put the GGUF arm at 0 prediction blocks and the safetensors arm
		// at 1 for the same checkpoint, which is the asymmetry this library
		// exists to remove. Neither reading can answer silently wrong: an MTP
		// block's tensors with no block to belong to are refused by name
		// ("a tensor dropped at conversion is a model that loads and is
		// wrong"), and a stated block whose tensors are absent is refused by
		// the missing tensor. .notes/divergences.md carries the row.
		//
		// This entry does not fire today: DeepseekV3ForCausalLM's own defaults
		// are not a convertible model (they state no expert count), so the
		// class SKIPS below. It is written down for the day it builds, and the
		// reasoning above is the evidence either way.
		"DeepseekV3ForCausalLM/num_nextn_predict_layers": "the reference reads it as 0 and no release omits it",
	}
}

// TestStatedDefaultsAreTheClasss holds every library file's own defaults to the
// transformers class they claim to describe.
//
// RULE 7: "An absent key takes the CLASS's default (the `??` default its
// library file states), never the tree's." A `?? <literal>` is therefore a
// claim about a dataclass, and nothing checked it: four statements shipped
// reading the REFERENCE CONVERTER's derivation where the class states a
// constant, and every one of them passed TestDenseHFClassDefaults, whose shared
// base config makes the derived value and the flat one the same number. A
// default that coincides reads exactly like a default that is right (RULE 10).
//
// The question is asked without parsing one expression: build the container
// from the class's recorded defaults, then DROP ONE KEY and build it again. If
// the container moves, the statement's own fallback for that key is not the
// class's value. A key the statement REQUIRES makes the second build fail,
// which is not a default at all and is skipped.
func TestStatedDefaultsAreTheClasss(t *testing.T) {
	cd := readClassDefaults(t)
	lib, err := modelLibrary()
	if err != nil {
		t.Fatal(err)
	}
	// Which head the class ships is the class's business: lm_head for most,
	// embed_out for GPT-NeoX, none at all where the embedding is tied -- and a
	// tied class handed a head is REFUSED ("which one is the head is not a
	// question this converter may guess at"), which would skip the class and
	// cover nothing. The first set that converts is the one the class means.
	heads := [][]string{{"lm_head.weight"}, {"embed_out.weight"}, nil}
	build := func(class string, head []string, keys map[string]any) (*Config, error) {
		keys["architectures"] = []string{class}
		b, err := json.Marshal(keys)
		if err != nil {
			return nil, err
		}
		c, err := readHFConfig(hfDir{fstest.MapFS{"config.json": {Data: b}}, "test"})
		if err != nil {
			return nil, err
		}
		ha, err := hfArchFor(hfDir{fstest.MapFS{}, "test"}, c, "")
		if err != nil {
			return nil, err
		}
		return ha.config(c, head)
	}
	without := func(keys map[string]any, drop string) map[string]any {
		out := make(map[string]any, len(keys))
		for k, v := range keys {
			if k != drop {
				out[k] = v
			}
		}
		return out
	}
	classes := slices.Sorted(maps2Keys(cd.Classes))
	compared, moved := 0, 0
	for _, class := range classes {
		if _, ok := lib[class]; !ok {
			continue // a class the library no longer states
		}
		t.Run(class, func(t *testing.T) {
			var full *Config
			var head []string
			var err error
			for _, h := range heads {
				if full, err = build(class, h, without(cd.Classes[class], "")); err == nil {
					head = h
					break
				}
			}
			if err != nil {
				// The class's own defaults are not always a convertible model
				// (a mixture with no expert count, a tower class). What the
				// gate can say about it is nothing, and it says so rather than
				// passing quietly.
				t.Skipf("the class's own defaults do not convert, so no default can be compared: %v", err)
			}
			keys := slices.Sorted(maps2Keys(cd.Classes[class]))
			for _, k := range keys {
				cfg, err := build(class, head, without(cd.Classes[class], k))
				if err != nil {
					continue // a key the statement requires, not one it defaults
				}
				compared++
				if why := configMoved(full, cfg); why != "" {
					moved++
					if reason, ok := defaultsDiffer()[class+"/"+k]; ok {
						t.Logf("%s's default differs from the class's deliberately (%s): %s", k, reason, why)
						continue
					}
					t.Errorf("dropping %s moves the container, so this file's own default for it is not the "+
						"class's %v: %s", k, cd.Classes[class][k], why)
				}
			}
		})
	}
	if compared == 0 {
		t.Fatal("no default compared -- this gate proved nothing")
	}
	t.Logf("transformers %s: %d defaults compared over %d classes, %d differing from the class",
		cd.Version, compared, len(classes), moved)
}

// configMoved names the first Config field that differs, or "" where the two
// are the same model. The stated programs and the pointers into the source are
// skipped: Blocks and Front are built from the same statement either way, and
// Generation is the release's own file.
func configMoved(a, b *Config) string {
	va, vb := reflect.ValueOf(*a.Config), reflect.ValueOf(*b.Config)
	for i := 0; i < va.NumField(); i++ {
		f := va.Type().Field(i)
		if !f.IsExported() || f.Name == "Blocks" || f.Name == "Front" || f.Name == "Generation" {
			continue
		}
		if x, y := va.Field(i).Interface(), vb.Field(i).Interface(); !reflect.DeepEqual(x, y) {
			return fmt.Sprintf("Config.%s %v became %v", f.Name, x, y)
		}
	}
	if a.Name != b.Name {
		return fmt.Sprintf("the graph %q became %q", a.Name, b.Name)
	}
	return ""
}

// maps2Keys is maps.Keys over a map with any value type, sorted by the caller.
func maps2Keys[V any](m map[string]V) func(func(string) bool) {
	return func(yield func(string) bool) {
		ks := make([]string, 0, len(m))
		for k := range m {
			ks = append(ks, k)
		}
		sort.Strings(ks)
		for _, k := range ks {
			if !yield(k) {
				return
			}
		}
	}
}

// TestClassDefaultsRecordEveryStatedClass: the data file is generated, and a
// class the library gains without a record is a class this gate silently does
// not cover (RULE 11d). The four with no reachable config class are listed by
// the generator itself, so the file says which it could not ask.
func TestClassDefaultsRecordEveryStatedClass(t *testing.T) {
	cd := readClassDefaults(t)
	lib, err := modelLibrary()
	if err != nil {
		t.Fatal(err)
	}
	var absent []string
	for _, c := range HFClasses() {
		if _, ok := cd.Classes[c]; ok {
			continue
		}
		if slices.Contains(cd.NoConfig, c) {
			continue
		}
		if _, ok := lib[c]; !ok {
			continue
		}
		absent = append(absent, c)
	}
	if len(absent) != 0 {
		t.Errorf("%d stated classes have no recorded defaults and are not listed as having no config "+
			"class: %s -- rerun scripts/genclassdefaults.py over convert.HFClasses()",
			len(absent), strings.Join(absent, ", "))
	}
}
