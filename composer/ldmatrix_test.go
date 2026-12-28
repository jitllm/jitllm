package composer_test

import (
	"fmt"
	"os"
	"os/exec"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/composer/ir"
	"github.com/jitllm/jitllm/composer/ptx"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

// offlineMatrix is a stated card of arch (46 units), formed for as the engine
// states a card: what its API and architecture say of its tiles.
func offlineMatrix(t *testing.T, arch string) composer.Device {
	t.Helper()
	off, err := backend.OpenOffline(backend.Target{API: "ptx", Arch: arch, Units: 46}, backend.Opts{})
	if err != nil {
		t.Fatal(err)
	}
	return composer.Device{Kind: composer.DeviceGPU, Slots: off.Slots(), Lanes: 32, Units: 46, Regs: 40, ThreadRegs: 255,
		Shared: off.SharedPerMultiprocessor(), GroupShared: backend.GroupShared(off), ExactDiv: true, HalfPairs: true, VectorLoads: true, Matrix: [3]int{16, 16, 16},
		Fragment: backend.Fragment(off), LdMatrix: backend.TileLdMatrix(off)}
}

// matrixPTX is the PTX of every kernel on the matrix unit of a projection of
// 512 rows, with the kernel's IR.
func matrixPTX(t *testing.T, dev composer.Device, arch string) (srcs []string, kernels []*ir.Kernel) {
	t.Helper()
	b := graph.New()
	b.Out(b.MatVec(b.In("x", 4096), jlm.RoleFFNUp, 4096))
	_, codes, err := composer.Default().Form(composer.Request{Graph: b.G,
		Formats: map[jlm.Role]jlm.Type{jlm.RoleFFNUp: jlm.TypeQ4S},
		Step:    composer.Step{Rows: 512, Page: 64, Keys: 1, ActWindow: 32}, Device: dev})
	if err != nil {
		t.Fatal(err)
	}
	for i, c := range codes {
		if c.GPU == nil || !strings.HasSuffix(c.Name, ".matrix") {
			continue
		}
		src, err := ptx.Lower(c.GPU, arch)
		if err != nil {
			t.Fatalf("%s: %v", c.Name, err)
		}
		if dir := os.Getenv("JITLLM_PTX_DUMP"); dir != "" {
			if err := os.WriteFile(fmt.Sprintf("%s/%s-%d-%s.ptx", dir, strings.ReplaceAll(strings.TrimPrefix(t.Name(), "TestStagedFragmentsLoadWithLdmatrix/"), "/", "_"), i, c.Name), []byte(src), 0o644); err != nil {
				t.Fatal(err)
			}
		}
		srcs, kernels = append(srcs, src), append(kernels, c.GPU)
	}
	return srcs, kernels
}

// TestStagedFragmentsLoadWithLdmatrix forms a prompt-sized projection on the
// matrix unit for each stated card and counts, in the PTX, what its staged
// fragments are loaded with. Each tile load the pass states collective is one
// ldmatrix.x4 (a 16x16 tile is four atoms) and no fragment word is loaded
// alone; with the capability off, or on the quad-pair layout that has no
// ldmatrix, none is emitted and the words are loaded as before.
func TestStagedFragmentsLoadWithLdmatrix(t *testing.T) {
	for _, arch := range []string{"sm_89", "sm_80", "sm_75", "sm_70"} {
		have := ptx.LdMatrixTiles(arch)
		for _, off := range []bool{false, true} {
			name := arch
			if off {
				name += "/without"
			}
			t.Run(name, func(t *testing.T) {
				dev := offlineMatrix(t, arch)
				if dev.LdMatrix != have {
					t.Fatalf("the device states LdMatrix %v on %s, the lowering %v", dev.LdMatrix, arch, have)
				}
				dev.LdMatrix = dev.LdMatrix && !off
				srcs, kernels := matrixPTX(t, dev, arch)
				if len(srcs) == 0 {
					t.Fatal("no kernel formed on the matrix unit")
				}
				for i, src := range srcs {
					collective, tiles := 0, 0
					for _, o := range kernels[i].Ops {
						if o.Kind != ir.OpTileLoad || o.Tile.Use == ir.TileAcc {
							continue
						}
						tiles++
						if ir.Collective(o) {
							collective++
							if o.Tile.Rows != 16 || o.Tile.Cols != 16 {
								t.Fatalf("kernel %d: a collective load of %v: the count below assumes 16x16", i, *o.Tile)
							}
						}
					}
					got, words := strings.Count(src, "ldmatrix.sync.aligned.m8n8.x4.shared.b16"), strings.Count(src, "ld.shared.b32")
					if tiles == 0 && have {
						t.Fatalf("kernel %d loads no operand tile", i)
					}
					switch {
					case have && !off:
						if collective != tiles || got != tiles || words != 0 {
							t.Fatalf("kernel %d: %d of %d operand tiles collective, %d ldmatrix, %d word loads", i, collective, tiles, got, words)
						}
					default:
						if collective != 0 || strings.Contains(src, "ldmatrix") || have && words == 0 {
							t.Fatalf("kernel %d: %d collective loads, %d ldmatrix, %d word loads with ldmatrix unavailable or off", i, collective, got, words)
						}
					}
					p, err := exec.LookPath("ptxas")
					if err != nil {
						t.Logf("ptxas is not on this host: the PTX was counted, not assembled")
						continue
					}
					file := fmt.Sprintf("%s/k%d.ptx", t.TempDir(), i)
					if err := os.WriteFile(file, []byte(src), 0o644); err != nil {
						t.Fatal(err)
					}
					if out, err := exec.Command(p, "-arch="+arch, "-o", os.DevNull, file).CombinedOutput(); err != nil {
						t.Fatalf("kernel %d: ptxas: %v\n%s", i, err, out)
					}
				}
			})
		}
	}
}
