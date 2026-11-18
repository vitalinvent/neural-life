package engine

import (
	"compress/gzip"
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"testing"
	"time"
)

func testConfig(dir string) Config {
	return Config{Width: 12, Height: 10, Workers: 3, InitialDensity: 0.3, TargetTPS: 2, MutationRate: 0.001,
		MutationStrength: 0.12, SurvivalThreshold: -0.88, BirthThreshold: 0.65,
		EnergyDrain: 0.0015, EnergyRecovery: 0.00015, Seed: 123, CheckpointDir: dir}
}

func TestStepIncrementsGeneration(t *testing.T) {
	e, err := New(testConfig(t.TempDir()), 1000)
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	before := e.Status()
	if err = e.Step(); err != nil {
		t.Fatal(err)
	}
	after := e.Status()
	if after.Generation != before.Generation+1 {
		t.Fatalf("generation: got %d want %d", after.Generation, before.Generation+1)
	}
	if after.Cells != 120 {
		t.Fatalf("cells: got %d want 120", after.Cells)
	}
}

func TestCheckpointRoundTrip(t *testing.T) {
	dir := t.TempDir()
	cfg := testConfig(dir)
	e, err := New(cfg, 1000)
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	for i := 0; i < 3; i++ {
		if err = e.Step(); err != nil {
			t.Fatal(err)
		}
	}
	before := e.Status()
	cellBefore, err := e.Cell(17)
	if err != nil {
		t.Fatal(err)
	}
	if _, err = e.SaveCheckpoint(dir, "test-run"); err != nil {
		t.Fatal(err)
	}
	if err = e.Reset(Config{Width: 8, Height: 8, Workers: 1, InitialDensity: 0.1, TargetTPS: 1, MutationRate: 0, Seed: 9, CheckpointDir: dir}); err != nil {
		t.Fatal(err)
	}
	if err = e.LoadCheckpoint(dir, "test-run"); err != nil {
		t.Fatal(err)
	}
	after := e.Status()
	if after.Generation != before.Generation || after.Width != before.Width || after.Height != before.Height || after.Alive != before.Alive {
		t.Fatalf("status mismatch: before=%+v after=%+v", before, after)
	}
	cellAfter, err := e.Cell(17)
	if err != nil {
		t.Fatal(err)
	}
	if cellBefore.Alive != cellAfter.Alive || cellBefore.Age != cellAfter.Age || cellBefore.MeanAbsWeight != cellAfter.MeanAbsWeight {
		t.Fatalf("cell mismatch: before=%+v after=%+v", cellBefore, cellAfter)
	}
	if got := e.Config(); got.MutationStrength != cfg.MutationStrength || got.SurvivalThreshold != cfg.SurvivalThreshold || got.BirthThreshold != cfg.BirthThreshold || got.EnergyDrain != cfg.EnergyDrain || got.EnergyRecovery != cfg.EnergyRecovery {
		t.Fatalf("dynamic config mismatch after checkpoint restore: %+v", got)
	}
	if _, err = os.Stat(dir + "/test-run.nlc"); err != nil {
		t.Fatal(err)
	}
}

func TestSafeCheckpointName(t *testing.T) {
	for _, bad := range []string{"../oops", "/tmp/x", "a b", ""} {
		if _, err := SafeCheckpointName(bad); err == nil {
			t.Fatalf("expected invalid name %q", bad)
		}
	}
	if got, err := SafeCheckpointName("run_01.v1"); err != nil || got != "run_01.v1" {
		t.Fatalf("valid name rejected: %q %v", got, err)
	}
}

func TestZeroDynamicsParametersArePreserved(t *testing.T) {
	cfg := testConfig(t.TempDir())
	cfg.MutationStrength = 0
	cfg.SurvivalThreshold = 0
	cfg.BirthThreshold = 0
	cfg.EnergyDrain = 0
	cfg.EnergyRecovery = 0
	e, err := New(cfg, 1000)
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	got := e.Config()
	if got.MutationStrength != 0 || got.SurvivalThreshold != 0 || got.BirthThreshold != 0 || got.EnergyDrain != 0 || got.EnergyRecovery != 0 {
		t.Fatalf("zero parameters were changed during New: %+v", got)
	}
	if err := e.Reset(cfg); err != nil {
		t.Fatal(err)
	}
	got = e.Config()
	if got.MutationStrength != 0 || got.SurvivalThreshold != 0 || got.BirthThreshold != 0 || got.EnergyDrain != 0 || got.EnergyRecovery != 0 {
		t.Fatalf("zero parameters were changed during Reset: %+v", got)
	}
}

func TestLegacyCheckpointConfigDefaultsOnlyMissingFields(t *testing.T) {
	legacy := []byte(`{"width":12,"height":10,"workers":3,"targetTps":2,"mutationRate":0.001}`)
	got := normalizeCheckpointConfig(legacy, Config{Width: 12, Height: 10, Workers: 3, TargetTPS: 2})
	if got.MutationStrength != 0.12 || got.SurvivalThreshold != -0.88 || got.BirthThreshold != 0.65 || got.EnergyDrain != 0.0015 || got.EnergyRecovery != 0.00015 {
		t.Fatalf("legacy defaults not applied: %+v", got)
	}
	current := []byte(`{"width":12,"height":10,"workers":3,"targetTps":2,"mutationStrength":0,"survivalThreshold":0,"birthThreshold":0,"energyDrain":0,"energyRecovery":0}`)
	got = normalizeCheckpointConfig(current, Config{Width: 12, Height: 10, Workers: 3, TargetTPS: 2})
	if got.MutationStrength != 0 || got.SurvivalThreshold != 0 || got.BirthThreshold != 0 || got.EnergyDrain != 0 || got.EnergyRecovery != 0 {
		t.Fatalf("explicit zero values were not preserved: %+v", got)
	}
}

func TestCheckpointKeepsCurrentRuntimeEndpoints(t *testing.T) {
	checkpointDir := t.TempDir()
	sourceCfg := testConfig(checkpointDir)
	source, err := New(sourceCfg, 1000)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := source.SaveCheckpoint(checkpointDir, "portable"); err != nil {
		t.Fatal(err)
	}
	source.Close()

	activeDir := t.TempDir()
	destinationCfg := testConfig(activeDir)
	destinationCfg.BackendMode = "cpu"
	destinationCfg.GPUURL = "http://gpu-worker.local:8091"
	destination, err := New(destinationCfg, 1000)
	if err != nil {
		t.Fatal(err)
	}
	defer destination.Close()
	if err := destination.LoadCheckpoint(checkpointDir, "portable"); err != nil {
		t.Fatal(err)
	}
	got := destination.Config()
	if got.BackendMode != "cpu" || got.GPUURL != destinationCfg.GPUURL || got.CheckpointDir != activeDir {
		t.Fatalf("checkpoint overwrote deployment-specific settings: %+v", got)
	}
}

func waitForGeneration(t *testing.T, e *Engine, min uint64, timeout time.Duration) {
	t.Helper()
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		if e.Status().Generation >= min {
			return
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatalf("generation did not reach %d; current=%d", min, e.Status().Generation)
}

func TestLiveSpeedUpdateInterruptsSchedulerWait(t *testing.T) {
	cfg := testConfig(t.TempDir())
	cfg.TargetTPS = 0.1
	e, err := New(cfg, 1000)
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	e.Start()
	waitForGeneration(t, e, 1, 2*time.Second)
	updated := e.Config()
	updated.TargetTPS = 60
	if err := e.UpdateLiveConfig(updated); err != nil {
		t.Fatal(err)
	}
	waitForGeneration(t, e, 2, time.Second)
	e.Pause()
}

func TestPauseStopsScheduledGenerationsImmediately(t *testing.T) {
	cfg := testConfig(t.TempDir())
	cfg.TargetTPS = 0.1
	e, err := New(cfg, 1000)
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	e.Start()
	waitForGeneration(t, e, 1, 2*time.Second)
	e.Pause()
	pausedAt := e.Status().Generation
	time.Sleep(150 * time.Millisecond)
	if got := e.Status().Generation; got != pausedAt {
		t.Fatalf("generation advanced after Pause: before=%d after=%d", pausedAt, got)
	}
}

func TestV3SpeciesAndFrame(t *testing.T) {
	cfg := Config{Width: 8, Height: 8, Workers: 1, InitialDensity: 0.5, TargetTPS: 1, MutationRate: 0, Seed: 17, CheckpointDir: t.TempDir(), BackendMode: "cpu"}
	e, err := New(cfg, 1024)
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	if len(e.Config().Species) != 3 {
		t.Fatalf("expected default species, got %d", len(e.Config().Species))
	}
	frame := e.Frame()
	if string(frame[:4]) != "NLF2" || len(frame) != 20+64*3 {
		t.Fatalf("unexpected v3 frame length/header: %q %d", frame[:4], len(frame))
	}
	if _, err = e.Cell(0); err != nil {
		t.Fatal(err)
	}
}

func TestNLF2FrameUsesThreeByteCellStrideAndPreservesSpecies(t *testing.T) {
	cfg := Config{Width: 8, Height: 8, Workers: 1, InitialDensity: 0, TargetTPS: 1, Seed: 9, CheckpointDir: t.TempDir(), BackendMode: "cpu"}
	e, err := New(cfg, 1024)
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()

	e.mu.Lock()
	e.states[0] = CellState{Alive: true, Species: 2, Energy: 0.5}
	e.states[1] = CellState{Alive: false, Species: 1, Energy: 0.25}
	e.states[8] = CellState{Alive: true, Species: 1, Energy: 0.75}
	e.states[63] = CellState{Alive: true, Species: 2, Energy: 1}
	e.mu.Unlock()

	frame := e.Frame()
	if len(frame) != 20+64*3 {
		t.Fatalf("NLF2 frame size mismatch: %d", len(frame))
	}
	checks := []struct {
		cell    int
		alive   byte
		energy  byte
		species byte
	}{{0, 1, 127, 2}, {1, 0, 63, 1}, {8, 1, 191, 1}, {63, 1, 255, 2}}
	for _, check := range checks {
		off := 20 + check.cell*3
		if frame[off] != check.alive || frame[off+1] != check.energy || frame[off+2] != check.species {
			t.Errorf("cell %d serialized incorrectly: got [%d %d %d], want [%d %d %d]", check.cell, frame[off], frame[off+1], frame[off+2], check.alive, check.energy, check.species)
		}
	}
}

func TestV3RuleCompileAndApplyConfig(t *testing.T) {
	cfg := Config{Width: 8, Height: 8, Workers: 1, InitialDensity: 0.2, TargetTPS: 1, MutationRate: 0, Seed: 4, CheckpointDir: t.TempDir(), BackendMode: "cpu"}
	e, err := New(cfg, 1024)
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	if err = e.SetInteractionRule("when neighbor_alive: energy += 0.01", true); err != nil {
		t.Fatal(err)
	}
	if !e.Config().RuleEnabled {
		t.Fatal("rule flag not enabled")
	}
	if err = e.SetInteractionRule("", false); err != nil {
		t.Fatal(err)
	}
	if e.Config().RuleEnabled {
		t.Fatal("rule flag not disabled")
	}
}

func TestStrictGPUDoesNotRunCPUWhenUnavailable(t *testing.T) {
	cfg := Config{Width: 8, Height: 8, Workers: 1, InitialDensity: 0.2, TargetTPS: 1, MutationRate: 0, Seed: 1, CheckpointDir: t.TempDir(), BackendMode: "cpu"}
	e, err := New(cfg, 1024)
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	e.mu.Lock()
	e.cfg.BackendMode = "gpu"
	e.gpuReady = false
	e.gpuReason = "test: CUDA unavailable"
	before := e.generation
	err = e.stepLocked()
	after := e.generation
	e.mu.Unlock()
	if err == nil {
		t.Fatal("expected strict GPU error")
	}
	if after != before {
		t.Fatalf("strict GPU mode advanced generation on CPU: %d -> %d", before, after)
	}
}

func TestV4CheckpointPersistsSpeciesTraitsStaminaAndRuleSource(t *testing.T) {
	dir := t.TempDir()
	cfg := Config{Width: 8, Height: 8, Workers: 1, InitialDensity: 0.4, TargetTPS: 1, MutationRate: 0, Seed: 91, CheckpointDir: dir, BackendMode: "cpu"}
	src, err := New(cfg, 1024)
	if err != nil {
		t.Fatal(err)
	}
	defer src.Close()
	cfg.Species = DefaultSpecies()
	cfg.Species[2].FoodMask = 7
	cfg.Species[2].MaxPopulationPercent = 18
	cfg.Species[2].HuntGain = 0.73
	cfg.Species[2].Protection = 0.42
	cfg.Species[0].Traits = map[string]float64{"toxicity": 0.65}
	cfg.TraitDefinitions = []TraitDefinition{{Key: "toxicity", Name: "Ядовитость", Default: 0.2, Min: 0, Max: 1}}
	if err = src.Reset(cfg); err != nil {
		t.Fatal(err)
	}
	if err = src.SetInteractionRule("when neighbor_species == 1: energy += 0.01", true); err != nil {
		t.Fatal(err)
	}
	id := int64(7)
	c := src.Config()
	c.ActiveRuleID = &id
	c.ActiveRuleVersion = 3
	if err = src.UpdateLiveConfig(c); err != nil {
		t.Fatal(err)
	}
	src.births[0], src.deaths[2], src.eaten[2] = 101, 22, 17
	src.mu.Lock()
	src.states[0].Stamina = 0.37
	src.mu.Unlock()
	if _, err = src.SaveCheckpoint(dir, "v4"); err != nil {
		t.Fatal(err)
	}
	dst, err := New(cfg, 1024)
	if err != nil {
		t.Fatal(err)
	}
	defer dst.Close()
	if err = dst.LoadCheckpoint(dir, "v4"); err != nil {
		t.Fatal(err)
	}
	got := dst.Config()
	if !got.RuleEnabled || got.ActiveRuleCode == "" || got.ActiveRuleID == nil || *got.ActiveRuleID != 7 || got.ActiveRuleVersion != 3 {
		t.Fatalf("active rule metadata not restored: %+v", got)
	}
	if len(got.Species) != 3 || got.Species[2].FoodMask != 7 || got.Species[2].MaxPopulationPercent != 18 || got.Species[2].HuntGain != 0.73 || got.Species[2].Protection != 0.42 {
		t.Fatalf("species settings not restored: %+v", got.Species)
	}
	if len(got.TraitDefinitions) != 1 || got.Species[0].Traits["toxicity"] != 0.65 {
		t.Fatalf("custom traits not restored: %+v %+v", got.TraitDefinitions, got.Species[0].Traits)
	}
	if len(dst.ruleProgram.Ops) != 1 {
		t.Fatalf("compiled rule not restored: %+v", dst.ruleProgram)
	}
	if dst.states[0].Stamina < 0.369 || dst.states[0].Stamina > 0.371 {
		t.Fatalf("per-cell stamina not restored: %v", dst.states[0].Stamina)
	}
	if dst.births[0] != 101 || dst.deaths[2] != 22 || dst.eaten[2] != 17 {
		t.Fatalf("species event counters not restored: births=%v deaths=%v eaten=%v", dst.births, dst.deaths, dst.eaten)
	}
}

func TestInitialFillModesPreserveUniformAndRandomizeSpecies(t *testing.T) {
	if got := normalizeConfig(Config{}).InitialMode; got != "random" {
		t.Fatalf("new default initial mode = %q, want random", got)
	}
	base := Config{Width: 64, Height: 64, Workers: 1, InitialDensity: 1, TargetTPS: 1, MutationRate: 0, Seed: 1234, CheckpointDir: t.TempDir(), BackendMode: "cpu", InitialMode: "uniform"}
	uniform, err := New(base, 10000)
	if err != nil {
		t.Fatal(err)
	}
	defer uniform.Close()
	if uniform.SpeciesCounts()[1] != 0 || uniform.SpeciesCounts()[2] != 0 {
		t.Fatalf("uniform fill should retain the legacy single-species behavior: %+v", uniform.SpeciesCounts())
	}
	if uniform.SpeciesCounts()[0] != 4096 {
		t.Fatalf("expected all 4096 cells to be species 0: %+v", uniform.SpeciesCounts())
	}
	base.InitialMode = "random"
	random, err := New(base, 10000)
	if err != nil {
		t.Fatal(err)
	}
	defer random.Close()
	counts := random.SpeciesCounts()
	if counts[0] == 0 || counts[1] == 0 || counts[2] == 0 {
		t.Fatalf("random mode should distribute all configured species: %+v", counts)
	}
}

func TestLoadsLegacyV1CheckpointAsSpeciesZero(t *testing.T) {
	dir := t.TempDir()
	cfg := testConfig(dir)
	src, err := New(cfg, 1000)
	if err != nil {
		t.Fatal(err)
	}
	defer src.Close()
	f, err := os.Create(dir + "/legacy.nlc")
	if err != nil {
		t.Fatal(err)
	}
	src.mu.RLock()
	h := checkpointHeader{Version: 1, InputSize: InputSize, HiddenSize: HiddenSize, OutputSize: OutputSize, WeightCount: WeightCount, Config: src.cfg, Generation: 17}
	meta, _ := json.Marshal(h)
	_, err = f.Write([]byte("NLCK"))
	var fixed [6]byte
	binary.LittleEndian.PutUint16(fixed[:2], 1)
	binary.LittleEndian.PutUint32(fixed[2:], uint32(len(meta)))
	if err == nil {
		_, err = f.Write(fixed[:])
	}
	if err == nil {
		_, err = f.Write(meta)
	}
	gz := gzip.NewWriter(f)
	for _, st := range src.states {
		rec := make([]byte, stateRecordBytesV1)
		if st.Alive {
			rec[0] = 1
		}
		binary.LittleEndian.PutUint32(rec[1:5], math.Float32bits(st.Energy))
		binary.LittleEndian.PutUint32(rec[5:9], st.Age)
		off := 9
		for _, v := range st.Memory {
			binary.LittleEndian.PutUint32(rec[off:off+4], math.Float32bits(v))
			off += 4
		}
		if _, err = gz.Write(rec); err != nil {
			break
		}
	}
	b := make([]byte, len(src.weights)*4)
	for i, v := range src.weights {
		binary.LittleEndian.PutUint32(b[i*4:], math.Float32bits(v))
	}
	if err == nil {
		_, err = gz.Write(b)
	}
	src.mu.RUnlock()
	if closeErr := gz.Close(); err == nil {
		err = closeErr
	}
	if closeErr := f.Close(); err == nil {
		err = closeErr
	}
	if err != nil {
		t.Fatal(err)
	}
	dst, err := New(cfg, 1000)
	if err != nil {
		t.Fatal(err)
	}
	defer dst.Close()
	if err = dst.LoadCheckpoint(dir, "legacy"); err != nil {
		t.Fatal(err)
	}
	if dst.Status().Generation != 17 {
		t.Fatalf("generation not restored: %d", dst.Status().Generation)
	}
	for i, st := range dst.states {
		if st.Stamina != speciesByID(dst.cfg, 0).Stamina {
			t.Fatalf("legacy cell %d should receive default stamina, got %v", i, st.Stamina)
		}
		if st.Species != 0 {
			t.Fatalf("legacy cell %d should default to species 0, got %d", i, st.Species)
		}
	}
}

func TestV4SpeciesTraitsApplyLiveAndValidatePopulationCap(t *testing.T) {
	cfg := testConfig(t.TempDir())
	cfg.BackendMode = "cpu"
	cfg.Species = DefaultSpecies()
	e, err := New(cfg, 1000)
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	c := e.Config()
	c.TraitDefinitions = []TraitDefinition{{Key: "armor", Name: "Броня", Default: 0.2, Min: 0, Max: 1}}
	c.Species[0].Traits = map[string]float64{"armor": 0.7}
	c.Species[0].MaxPopulationPercent = 60
	c.Species[2].FoodMask = 7
	c.Species[2].MutationRate = 0
	if err = e.UpdateLiveConfig(c); err != nil {
		t.Fatal(err)
	}
	got := e.Config()
	if got.Species[0].Traits["armor"] != 0.7 || got.Species[0].MaxPopulationPercent != 60 || got.Species[2].MutationRate != 0 {
		t.Fatalf("live species config lost: %+v", got.Species)
	}
	bad := got
	bad.TraitDefinitions = []TraitDefinition{{Key: "armor", Name: "Броня", Default: 0.2, Min: 0, Max: 0.5}}
	if err = e.UpdateLiveConfig(bad); err == nil {
		t.Fatal("expected out-of-range custom trait to be rejected")
	}
}
