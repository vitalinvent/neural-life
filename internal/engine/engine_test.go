package engine

import (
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
