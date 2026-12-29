// Command modelfree runs every test of the four modules on whatever host CI
// gives it, with no model download and no GPU, and writes what was SKIPPED into
// the job summary. .github/scripts/test-model-free.sh runs it; it is Go rather
// than shell so that one program runs on Linux, macOS and Windows alike.
//
//	go run ./scripts/modelfree
//	go run ./scripts/modelfree -race [-part i/n]
//
// -race runs only racePkgs, the packages where goroutines meet, under the
// race detector (which needs cgo: CGO_ENABLED=1). -part i/n runs the i-th of
// n parts of them, so CI runs the parts as parallel jobs: the i-th shard of
// each of raceSplit's packages, and in part 1 the rest.
//
// A skip is not a pass. This does not hide skips; it lists each one with the
// reason the test printed, so a reader of a green run can see what it did not
// prove.
//
// JITLLM_MODEL_FREE=1 is the one switch. A test whose model, fixture or
// reference is not on the box reports it through testmodels.Missing, which
// FAILS the test anywhere else (RULE 11: a missing artefact is a task) and
// skips it here with the same message. A device arm skips on a host with no
// GPU whatever the switch says.
//
// The model directory is a fresh one holding only what the repository commits:
// testdata/models/stories260K.gguf and the container this build converts from
// it, so every gate that runs on stories260K runs here, on the CPU. A
// JITLLM_MODELS already in the environment is replaced, not read.
//
// JITLLM_TEST_TIMES, where set, is a file of each top-level test's seconds
// on this kind of runner: a run deals a sharded package's tests by it and
// writes this run's times back (CI keeps it in the Actions cache per OS and
// architecture).
//
// Left out: ./dev/bench, the measurements with throughput floors (RULE 4 puts
// perf floors there), since a shared runner is not a quiet box; ./ui/stage,
// which CI's ui job runs beside the app's build; and ./backend on
// macOS only (see notRun).
package main

import (
	"bufio"
	"cmp"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"maps"
	"os"
	"os/exec"
	"path"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"strings"
)

// notRun names each package left out of the run, and why; the summary repeats
// it, so a reader sees what was never attempted beside what skipped.
func notRun() map[string]string {
	m := map[string]string{
		"github.com/jitllm/jitllm/dev/bench": "perf floors, which want a quiet box: RULE 4",
		"github.com/jitllm/jitllm/ui/stage":  "run by CI's ui job, with the app's build",
	}
	// The macOS runner exposes Apple's paravirtual Metal device, whose
	// pipelines allow 512 threads where the backend's gates force 1024-thread
	// splits (argmaxrows, matvec at split 32 and 64), so Compile refuses them
	// and the gates fail. The Linux and Windows runners, which have no GPU,
	// still run the package.
	if runtime.GOOS == "darwin" {
		m["github.com/jitllm/jitllm/backend"] = "the runner's paravirtual Metal device allows 512-thread pipelines; the gates force 1024"
	}
	return m
}

// sharded names the packages whose one test binary would come near goTest's
// -timeout on the slowest runner (macOS, the one with a GPU), and how many
// binaries each is run as. Each shard holds a share of the package's
// top-level tests under the same timeout, so a hung test still fails its
// shard.
func sharded() map[string]int {
	return map[string]int{
		"github.com/jitllm/jitllm/engine":   4,
		"github.com/jitllm/jitllm/composer": 3,
	}
}

type testRun struct {
	name, dir string
	args      []string
}

// shards lists pkg's top-level tests and deals them into n runs (deal), each
// a -run of the names it holds.
func shards(dir, pkg string, n int, times map[string]float64) ([]testRun, error) {
	names, err := tests(dir, pkg)
	if err != nil {
		return nil, err
	}
	parts := deal(names, n, trimPkg(pkg), times)
	base := pkg[strings.LastIndex(pkg, "/")+1:]
	var runs []testRun
	for i, p := range parts {
		if len(p) == 0 {
			continue
		}
		runs = append(runs, testRun{fmt.Sprintf("%s-%d", base, i+1), dir, []string{"-run", "^(" + strings.Join(p, "|") + ")$", pkg}})
	}
	return runs, nil
}

// tests lists pkg's top-level tests, with flags as the run will build it.
func tests(dir, pkg string, flags ...string) ([]string, error) {
	cmd := exec.Command("go", append(append([]string{"test"}, flags...), "-list", ".", pkg)...)
	cmd.Dir = dir
	cmd.Stderr = os.Stderr
	b, err := cmd.Output()
	if err != nil {
		return nil, fmt.Errorf("go test -list %s: %w", pkg, err)
	}
	var names []string
	for _, f := range strings.Fields(string(b)) {
		if strings.HasPrefix(f, "Test") || strings.HasPrefix(f, "Example") || strings.HasPrefix(f, "Fuzz") {
			names = append(names, f)
		}
	}
	if len(names) == 0 {
		return nil, fmt.Errorf("go test -list %s: no tests listed", pkg)
	}
	return names, nil
}

// deal splits package pkg's tests into n parts: longest first onto the part
// holding the fewest seconds where times records any of them (a test it
// lacks counts as the package's mean), round-robin where it records none.
func deal(names []string, n int, pkg string, times map[string]float64) [][]string {
	parts := make([][]string, n)
	var sum float64
	var known int
	for _, t := range names {
		if s, ok := times[pkg+" "+t]; ok {
			sum += s
			known++
		}
	}
	if known == 0 {
		for i, t := range names {
			parts[i%n] = append(parts[i%n], regexp.QuoteMeta(t))
		}
		return parts
	}
	secs := func(t string) float64 {
		if s, ok := times[pkg+" "+t]; ok {
			return s
		}
		return sum / float64(known)
	}
	byTime := slices.Clone(names)
	slices.SortStableFunc(byTime, func(a, b string) int { return cmp.Compare(secs(b), secs(a)) })
	load := make([]float64, n)
	for _, t := range byTime {
		i := slices.Index(load, slices.Min(load))
		load[i] += secs(t)
		parts[i] = append(parts[i], regexp.QuoteMeta(t))
	}
	return parts
}

// racePkgs is what -race runs, by module directory: the packages where the
// engine's goroutines meet -- the pool and its crews, the CPU device's
// executions, the engine's sessions, steps and batches, the server's step
// loop.
func racePkgs() map[string][]string {
	return map[string][]string{
		".":      {"./sched", "./engine/device/cpudev", "./engine/device/cpu", "./engine"},
		"server": {"./..."},
	}
}

// raceSplit names racePkgs' packages too long under the detector for one CI
// job beside the rest: each is dealt across -part's parts, so that no part
// takes longer than the test job.
func raceSplit() []string {
	return []string{"github.com/jitllm/jitllm/engine", "github.com/jitllm/jitllm/server"}
}

// part is -part's i/n.
type part struct{ i, n int }

func main() {
	race := flag.Bool("race", false, "run racePkgs under the race detector, and nothing else")
	which := flag.String("part", "1/1", "with -race, run part i/n of racePkgs")
	flag.Parse()
	var p part
	if _, err := fmt.Sscanf(*which, "%d/%d", &p.i, &p.n); err != nil || p.i < 1 || p.i > p.n {
		fatal(fmt.Errorf("-part %q: want i/n with 1 <= i <= n", *which))
	}
	if !modelFree(*race, p) {
		os.Exit(1)
	}
}

// modelFree runs it all, or under -race racePkgs' part p, and reports whether
// everything that ran passed; a return rather than an exit, so the temporary
// directories are removed.
func modelFree(race bool, p part) bool {
	root, err := moduleRoot()
	if err != nil {
		fatal(err)
	}
	models, err := os.MkdirTemp("", "jitllm-models-")
	if err != nil {
		fatal(err)
	}
	defer os.RemoveAll(models)
	out, err := os.MkdirTemp("", "jitllm-tests-")
	if err != nil {
		fatal(err)
	}
	defer os.RemoveAll(out)
	os.Setenv("JITLLM_MODEL_FREE", "1")
	os.Setenv("JITLLM_MODELS", models)

	failed := false
	group("convert stories260K")
	gguf := filepath.Join(models, "stories260K.gguf")
	if err := copyFile(filepath.Join(root, "testdata", "models", "stories260K.gguf"), gguf); err != nil {
		fatal(err)
	}
	if err := run(root, os.Stdout, "go", "run", "./cmd/jitllm", "convert", gguf, filepath.Join(models, "stories260K.jlm")); err != nil {
		fmt.Println("::error::converting the committed stories260K failed")
		failed = true
	}
	endGroup()

	skip := notRun()
	timesPath := os.Getenv("JITLLM_TEST_TIMES")
	var runs []testRun
	var times map[string]float64
	if race {
		// The parts are dealt round-robin, not by the test times: each part is
		// its own job, and two jobs that restored different times would deal
		// a test to both or to neither. Times under the detector are not the
		// test job's, so none are written either.
		timesPath, skip = "", nil
		runs = raceRuns(root, p)
	} else {
		runs, times = allRuns(root, skip, timesPath)
	}

	var results []result
	for _, r := range runs {
		res, ok := goTest(r.name, r.dir, out, r.args)
		results = append(results, res)
		if !ok {
			fmt.Printf("::error::go test (%s) failed\n", r.name)
			failed = true
		}
	}
	if timesPath != "" {
		if err := writeTimes(timesPath, times, results); err != nil {
			fmt.Printf("::warning::writing the test times: %v\n", err)
		}
	}
	if err := summarize(results, skip, race, p); err != nil {
		fmt.Printf("::error::writing the summary: %v\n", err)
		failed = true
	}
	return !failed
}

// raceRuns is part p of racePkgs: the p.i-th of p.n shards of each of
// raceSplit's packages, and in part 1 every other package.
func raceRuns(root string, p part) []testRun {
	pkgs := racePkgs()
	var runs []testRun
	for _, dir := range slices.Sorted(maps.Keys(pkgs)) {
		d := filepath.Join(root, dir)
		listed, err := list(d, pkgs[dir]...)
		if err != nil {
			fatal(err)
		}
		var whole []string
		for _, pkg := range listed {
			if !slices.Contains(raceSplit(), pkg) {
				whole = append(whole, pkg)
				continue
			}
			names, err := tests(d, pkg, "-race")
			if err != nil {
				fatal(err)
			}
			if mine := deal(names, p.n, trimPkg(pkg), nil)[p.i-1]; len(mine) > 0 {
				name := fmt.Sprintf("race-%s-%d", path.Base(pkg), p.i)
				runs = append(runs, testRun{name, d, []string{"-race", "-run", "^(" + strings.Join(mine, "|") + ")$", pkg}})
			}
		}
		if p.i == 1 && len(whole) > 0 {
			name := "race-" + cmp.Or(strings.TrimPrefix(dir, "."), "root")
			runs = append(runs, testRun{name, d, append([]string{"-race"}, whole...)})
		}
	}
	return runs
}

// allRuns is every package of the four modules but skip's, the sharded ones
// dealt by the times at timesPath, and those times.
func allRuns(root string, skip map[string]string, timesPath string) ([]testRun, map[string]float64) {
	pkgs, err := list(root)
	if err != nil {
		fatal(err)
	}
	times, err := readTimes(timesPath)
	if err != nil {
		fmt.Printf("::warning::reading the test times: %v; shards are dealt round-robin\n", err)
	}
	split := sharded()
	var rootPkgs []string
	for _, p := range pkgs {
		_, skipped := skip[p]
		_, alone := split[p]
		if !skipped && !alone {
			rootPkgs = append(rootPkgs, p)
		}
	}
	runs := []testRun{{"root", root, rootPkgs}}
	for _, p := range slices.Sorted(maps.Keys(split)) {
		sr, err := shards(root, p, split[p], times)
		if err != nil {
			fatal(err)
		}
		runs = append(runs, sr...)
	}
	// The jitllmtest tag builds the comparison implementations and the tier
	// forcing hooks, so the SSE tier's kernels run on an AVX2 runner. amd64
	// only: the tier does not exist elsewhere.
	if runtime.GOARCH == "amd64" {
		runs = append(runs, testRun{"sse-tier", root, []string{"-tags", "jitllmtest", "./engine/device/cpu", "./nn"}})
	}
	runs = append(runs, testRun{"server", filepath.Join(root, "server"), []string{"./..."}})
	runs = append(runs, testRun{"common", filepath.Join(root, "common"), []string{"./..."}})
	runs = append(runs, testRun{"tui", filepath.Join(root, "tui"), []string{"./..."}})
	uiPkgs, err := list(filepath.Join(root, "ui"))
	if err != nil {
		fatal(err)
	}
	uiPkgs = slices.DeleteFunc(uiPkgs, func(p string) bool { _, ok := skip[p]; return ok })
	return append(runs, testRun{"ui", filepath.Join(root, "ui"), uiPkgs}), times
}

// event is one line of `go test -json`.
type event struct {
	Action, Package, Test, Output string
	Elapsed                       float64
}

type row struct{ pkg, test, why string }

// timed is a top-level test that finished and the seconds it took.
type timed struct {
	pkg, test string
	secs      float64
}

type result struct {
	name                  string
	pass, fail, skip      int
	failed, skipped       []row
	took                  []timed
	buildFailed, exitFail bool
}

// goTest runs one `go test -json`, printing the package lines and the whole
// output of every failed test as it goes, and counts the top-level tests.
func goTest(name, dir, out string, args []string) (result, bool) {
	group("go test (" + name + ")")
	defer endGroup()
	res := result{name: name}
	log, err := os.Create(filepath.Join(out, name+".json"))
	if err != nil {
		fatal(err)
	}
	defer log.Close()

	cmd := exec.Command("go", append([]string{"test", "-count=1", "-timeout", "45m", "-json"}, args...)...)
	cmd.Dir = dir
	cmd.Stderr = os.Stdout
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		fatal(err)
	}
	if err := cmd.Start(); err != nil {
		fatal(err)
	}
	type key struct{ pkg, test string }
	buf := map[key][]string{}
	sc := bufio.NewScanner(io.TeeReader(stdout, log))
	sc.Buffer(make([]byte, 1<<20), 64<<20)
	for sc.Scan() {
		var e event
		if json.Unmarshal(sc.Bytes(), &e) != nil {
			fmt.Println(sc.Text()) // build errors arrive as plain text
			continue
		}
		k := key{e.Package, e.Test}
		switch {
		case e.Action == "build-output":
			fmt.Print(e.Output)
		case e.Action == "build-fail":
			res.buildFailed = true
		case e.Action == "output" && e.Test != "":
			buf[k] = append(buf[k], e.Output)
		case e.Action == "output":
			if strings.TrimSpace(e.Output) != "PASS" {
				fmt.Print(e.Output)
			}
		case e.Test == "":
		case e.Action == "fail" || e.Action == "skip" || e.Action == "pass":
			if e.Action == "fail" {
				fmt.Print(strings.Join(buf[k], ""))
			}
			if !strings.Contains(e.Test, "/") {
				r := row{trimPkg(e.Package), e.Test, reason(buf[k])}
				if e.Action != "skip" {
					res.took = append(res.took, timed{r.pkg, r.test, e.Elapsed})
				}
				switch e.Action {
				case "pass":
					res.pass++
				case "fail":
					res.fail++
					res.failed = append(res.failed, r)
				case "skip":
					res.skip++
					res.skipped = append(res.skipped, r)
				}
			}
			delete(buf, k)
		}
	}
	if err := sc.Err(); err != nil {
		fmt.Printf("::error::reading go test (%s): %v\n", name, err)
	}
	res.exitFail = cmd.Wait() != nil
	for _, t := range slowest(res.took, 5) {
		fmt.Printf("slow: %s %s %.0fs\n", t.pkg, t.test, t.secs)
	}
	return res, !res.exitFail && !res.buildFailed && sc.Err() == nil
}

func space() *regexp.Regexp {
	return regexp.MustCompile(`\s+`)
}

// reason is the last line a test printed that is not the harness's own.
func reason(lines []string) string {
	for i := len(lines) - 1; i >= 0; i-- {
		l := strings.TrimSpace(lines[i])
		if l == "" || strings.HasPrefix(l, "=== ") || strings.HasPrefix(l, "--- ") {
			continue
		}
		l = space().ReplaceAllString(l, " ")
		if len(l) > 220 {
			l = l[:220]
		}
		return l
	}
	return "(no reason printed)"
}

// summarize writes the counts per run, then every failure and skip with its
// reason, into the job summary (stdout outside Actions).
func summarize(results []result, skip map[string]string, race bool, p part) error {
	w := io.Writer(os.Stdout)
	if p := os.Getenv("GITHUB_STEP_SUMMARY"); p != "" {
		f, err := os.OpenFile(p, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
		if err != nil {
			return err
		}
		defer f.Close()
		w = f
	}
	var pass, fail, skipped int
	var failed, skips []row
	var took []timed
	for _, r := range results {
		pass += r.pass
		fail += r.fail
		skipped += r.skip
		failed = append(failed, r.failed...)
		skips = append(skips, r.skipped...)
		took = append(took, r.took...)
	}
	under := ""
	if race {
		under = " under -race"
		if p.n > 1 {
			under += fmt.Sprintf(", part %d/%d", p.i, p.n)
		}
	}
	fmt.Fprintf(w, "## Model-free tests%s, %s/%s\n\n", under, runtime.GOOS, runtime.GOARCH)
	fmt.Fprintf(w, "%d passed, %d failed, **%d skipped** (top-level tests)\n\n", pass, fail, skipped)
	fmt.Fprint(w, "| run | passed | failed | skipped |\n|---|---|---|---|\n")
	for _, r := range results {
		note := ""
		if r.buildFailed {
			note = " (a package did not build)"
		}
		fmt.Fprintf(w, "| %s%s | %d | %d | %d |\n", r.name, note, r.pass, r.fail, r.skip)
	}
	var left []string
	for p, why := range skip {
		left = append(left, fmt.Sprintf("`%s` (%s)", strings.TrimPrefix(p, "github.com/jitllm/jitllm/"), why))
	}
	slices.Sort(left)
	what := "Not run at all: " + strings.Join(left, ", ")
	if race {
		for dir, pkgs := range racePkgs() {
			for _, p := range pkgs {
				left = append(left, "`"+path.Join(dir, p)+"`")
			}
		}
		slices.Sort(left)
		what = "Under the detector: " + strings.Join(left, ", ")
		if p.n > 1 {
			what += fmt.Sprintf(" (this part: shard %d of %d of `%s`, and in part 1 the rest)", p.i, p.n, strings.Join(raceSplit(), "`, `"))
		}
		what += ". The test job runs every package without it"
	}
	fmt.Fprintf(w, "\n%s. The only model here is the committed stories260K; a test that needs "+
		"any other skips with MODEL MISSING. No GPU backend is exercised on these runners.\n\n", what)
	for _, s := range []summarizeRow{{"Failed", failed}, {"Skipped -- these proved nothing on this run", skips}} {
		if len(s.rows) == 0 {
			continue
		}
		fmt.Fprintf(w, "<details><summary>%s: %d</summary>\n\n| package | test | reason |\n|---|---|---|\n", s.title, len(s.rows))
		for _, r := range s.rows {
			fmt.Fprintf(w, "| `%s` | `%s` | %s |\n", r.pkg, r.test, strings.ReplaceAll(r.why, "|", "/"))
		}
		fmt.Fprint(w, "\n</details>\n\n")
	}
	// A package's test binary runs under goTest's -timeout, so the slowest
	// tests are what a slower runner pushes past it.
	if slow := slowest(took, 15); len(slow) > 0 {
		fmt.Fprint(w, "<details><summary>Slowest top-level tests</summary>\n\n| package | test | seconds |\n|---|---|---|\n")
		for _, t := range slow {
			fmt.Fprintf(w, "| `%s` | `%s` | %.0f |\n", t.pkg, t.test, t.secs)
		}
		fmt.Fprint(w, "\n</details>\n\n")
	}
	return nil
}

type summarizeRow struct {
	title string
	rows  []row
}

// trimPkg is pkg's path inside the module, "/" for its root.
func trimPkg(pkg string) string {
	if p := strings.TrimPrefix(pkg, "github.com/jitllm/jitllm"); p != "" {
		return p
	}
	return "/"
}

// readTimes is the seconds each top-level test took, by "pkg test", from
// path; none where path is unset or not written yet.
func readTimes(path string) (map[string]float64, error) {
	if path == "" {
		return nil, nil
	}
	b, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var m map[string]float64
	return m, json.Unmarshal(b, &m)
}

// writeTimes writes old with this run's times over it to path.
func writeTimes(path string, old map[string]float64, results []result) error {
	m := maps.Clone(old)
	if m == nil {
		m = map[string]float64{}
	}
	for _, r := range results {
		for _, t := range r.took {
			m[t.pkg+" "+t.test] = t.secs
		}
	}
	b, err := json.Marshal(m)
	if err != nil {
		return err
	}
	return os.WriteFile(path, b, 0o644)
}

// slowest is the n longest of took, longest first.
func slowest(took []timed, n int) []timed {
	s := slices.Clone(took)
	slices.SortFunc(s, func(a, b timed) int { return cmp.Compare(b.secs, a.secs) })
	return s[:min(n, len(s))]
}

// moduleRoot is the engine module's directory, wherever this was started from
// inside it.
func moduleRoot() (string, error) {
	b, err := exec.Command("go", "env", "GOMOD").Output()
	if err != nil {
		return "", fmt.Errorf("go env GOMOD: %w", err)
	}
	mod := strings.TrimSpace(string(b))
	if mod == "" || mod == os.DevNull {
		return "", fmt.Errorf("not inside a module")
	}
	dir := filepath.Dir(mod)
	// From inside server/, common/, ui/ or tui/, GOMOD is the nested module's.
	if base := filepath.Base(dir); base == "server" || base == "common" || base == "ui" || base == "tui" {
		dir = filepath.Dir(dir)
	}
	if _, err := os.Stat(filepath.Join(dir, "testdata", "models", "stories260K.gguf")); err != nil {
		return "", fmt.Errorf("%s is not the jitllm repository: %w", dir, err)
	}
	return dir, nil
}

// list is the import paths patterns name in the module at dir, ./... when
// none are given.
func list(dir string, patterns ...string) ([]string, error) {
	if len(patterns) == 0 {
		patterns = []string{"./..."}
	}
	cmd := exec.Command("go", append([]string{"list"}, patterns...)...)
	cmd.Dir = dir
	cmd.Stderr = os.Stderr
	b, err := cmd.Output()
	if err != nil {
		return nil, fmt.Errorf("go list in %s: %w", dir, err)
	}
	return strings.Fields(string(b)), nil
}

func run(dir string, out io.Writer, name string, args ...string) error {
	cmd := exec.Command(name, args...)
	cmd.Dir = dir
	cmd.Stdout = out
	cmd.Stderr = out
	return cmd.Run()
}

func copyFile(from, to string) error {
	b, err := os.ReadFile(from)
	if err != nil {
		return err
	}
	return os.WriteFile(to, b, 0o644)
}

func group(name string) { fmt.Printf("::group::%s\n", name) }
func endGroup()         { fmt.Println("::endgroup::") }

func fatal(err error) {
	fmt.Printf("::error::%v\n", err)
	os.Exit(1)
}
