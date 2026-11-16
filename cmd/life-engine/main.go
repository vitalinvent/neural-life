package main

import (
	"context"
	"log"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"syscall"
	"time"

	"neural-life/internal/engine"
	"neural-life/internal/httpapi"
	"neural-life/internal/persistence"
)

func main() {
	workers := envInt("LIFE_WORKERS", runtime.NumCPU())
	cfg := engine.Config{
		Width:             envInt("LIFE_WIDTH", 128),
		Height:            envInt("LIFE_HEIGHT", 128),
		Workers:           workers,
		InitialDensity:    envFloat("LIFE_INITIAL_DENSITY", 0.18),
		InitialMode:       envString("LIFE_INITIAL_MODE", "uniform"),
		TargetTPS:         envFloat("LIFE_TARGET_TPS", 5),
		MutationRate:      envFloat("LIFE_MUTATION_RATE", 0.001),
		MutationStrength:  envFloat("LIFE_MUTATION_STRENGTH", 0.12),
		SurvivalThreshold: envFloat("LIFE_SURVIVAL_THRESHOLD", -0.88),
		BirthThreshold:    envFloat("LIFE_BIRTH_THRESHOLD", 0.65),
		EnergyDrain:       envFloat("LIFE_ENERGY_DRAIN", 0.0015),
		EnergyRecovery:    envFloat("LIFE_ENERGY_RECOVERY", 0.00015),
		BackendMode:       envString("LIFE_BACKEND", "auto"),
		GPUURL:            envString("LIFE_GPU_URL", ""),
		Seed:              envInt64("LIFE_SEED", 42),
		CheckpointDir:     envString("LIFE_CHECKPOINT_DIR", "/data/checkpoints"),
	}
	maxCells := envInt("LIFE_MAX_CELLS", 1_000_000)

	eng, err := engine.New(cfg, maxCells)
	if err != nil {
		log.Fatalf("initialize engine: %v", err)
	}
	defer eng.Close()

	autoName := strings.TrimSpace(os.Getenv("LIFE_AUTOLOAD_CHECKPOINT"))
	if autoName == "" {
		autoName = "autosave"
	}
	if autoName != "off" {
		path := filepath.Join(cfg.CheckpointDir, autoName+".nlc")
		if _, statErr := os.Stat(path); statErr == nil {
			if err := eng.LoadCheckpoint(cfg.CheckpointDir, autoName); err != nil {
				log.Printf("WARNING: auto-load checkpoint %q failed: %v; continuing with a fresh grid", autoName, err)
			} else {
				log.Printf("Loaded checkpoint %q", autoName)
			}
		} else if !os.IsNotExist(statErr) {
			log.Printf("WARNING: cannot inspect auto-load checkpoint: %v", statErr)
		}
	}

	dbPath := envString("LIFE_DB_PATH", "./data/neural-aquarium.sqlite")
	if err := os.MkdirAll(filepath.Dir(dbPath), 0o750); err != nil {
		log.Fatalf("create data directory: %v", err)
	}
	store, err := persistence.Open(dbPath)
	if err != nil {
		log.Fatalf("open SQLite store: %v", err)
	}
	defer store.Close()
	if current := eng.Config(); current.RuleEnabled && current.ActiveRuleCode != "" {
		_ = eng.SetInteractionRule(current.ActiveRuleCode, true)
	} else if current.RuleEnabled && current.ActiveRuleID != nil {
		if saved, er := store.ListRules(); er == nil {
			for _, rr := range saved {
				if rr.ID == *current.ActiveRuleID {
					if er = eng.SetInteractionRule(rr.Code, true); er != nil {
						log.Printf("WARNING: active rule restore failed: %v", er)
					}
					break
				}
			}
		}
	}
	api := httpapi.New(eng, cfg.CheckpointDir, store)
	addr := envString("LIFE_ADDR", ":8080")
	srv := &http.Server{
		Addr:              addr,
		Handler:           api.Handler(),
		ReadHeaderTimeout: 5 * time.Second,
		IdleTimeout:       60 * time.Second,
	}
	serverErr := make(chan error, 1)
	go func() { serverErr <- srv.ListenAndServe() }()

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	st := eng.Status()
	log.Printf("Neural Aquarium listening on %s; grid=%dx%d; workers=%d; backend=%s; gpu=%s; cell-model=%d bytes",
		addr, st.Width, st.Height, st.Workers, st.Backend, st.GPUDevice, engine.CellModelBytes())

	select {
	case err := <-serverErr:
		if err != nil && err != http.ErrServerClosed {
			log.Printf("HTTP server stopped: %v", err)
		}
	case <-ctx.Done():
		log.Printf("shutdown signal received; pausing and writing autosave checkpoint")
		eng.Pause()
		if path, err := eng.SaveCheckpoint(eng.Config().CheckpointDir, "autosave"); err != nil {
			log.Printf("ERROR: autosave failed: %v", err)
		} else {
			log.Printf("autosave checkpoint written: %s", path)
		}
		shutdownCtx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		if err := srv.Shutdown(shutdownCtx); err != nil {
			log.Printf("HTTP shutdown: %v", err)
		}
	}
}

func envString(key, fallback string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return fallback
}
func envInt(key string, fallback int) int {
	v, err := strconv.Atoi(os.Getenv(key))
	if err != nil {
		return fallback
	}
	return v
}
func envInt64(key string, fallback int64) int64 {
	v, err := strconv.ParseInt(os.Getenv(key), 10, 64)
	if err != nil {
		return fallback
	}
	return v
}
func envFloat(key string, fallback float64) float64 {
	v, err := strconv.ParseFloat(os.Getenv(key), 64)
	if err != nil {
		return fallback
	}
	return v
}
