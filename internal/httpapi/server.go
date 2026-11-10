package httpapi

import (
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strconv"
	"strings"
	"time"

	"neural-life/internal/engine"
	"neural-life/internal/webui"
)

type Server struct {
	engine        *engine.Engine
	checkpointDir string
	mux           *http.ServeMux
}

func New(e *engine.Engine, checkpointDir string) *Server {
	s := &Server{engine: e, checkpointDir: checkpointDir, mux: http.NewServeMux()}
	s.routes()
	return s
}
func (s *Server) Handler() http.Handler { return s.mux }

func (s *Server) routes() {
	s.mux.HandleFunc("/healthz", func(w http.ResponseWriter, r *http.Request) { writeJSON(w, 200, map[string]any{"ok": true}) })
	s.mux.HandleFunc("/metrics", s.handleMetrics)
	s.mux.HandleFunc("/api/status", s.handleStatus)
	s.mux.HandleFunc("/api/config", s.handleConfig)
	s.mux.HandleFunc("/api/frame", s.handleFrame)
	s.mux.HandleFunc("/api/cells/", s.handleCell)
	s.mux.HandleFunc("/api/control/start", s.handleStart)
	s.mux.HandleFunc("/api/control/pause", s.handlePause)
	s.mux.HandleFunc("/api/control/stop", s.handleStop)
	s.mux.HandleFunc("/api/control/step", s.handleStep)
	s.mux.HandleFunc("/api/control/reset", s.handleReset)
	s.mux.HandleFunc("/api/checkpoints", s.handleCheckpoints)
	s.mux.HandleFunc("/api/checkpoints/save", s.handleSaveCheckpoint)
	s.mux.HandleFunc("/api/checkpoints/load", s.handleLoadCheckpoint)
	s.mux.Handle("/assets/", webui.Handler())
	s.mux.Handle("/", webui.Handler())
}

func (s *Server) handleStatus(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		methodNotAllowed(w)
		return
	}
	writeJSON(w, 200, s.engine.Status())
}
func (s *Server) handleConfig(w http.ResponseWriter, r *http.Request) {
	switch r.Method {
	case http.MethodGet:
		writeJSON(w, 200, s.engine.Config())
	case http.MethodPost:
		var req struct {
			TargetTPS         *float64 `json:"targetTps"`
			Workers           *int     `json:"workers"`
			MutationRate      *float64 `json:"mutationRate"`
			MutationStrength  *float64 `json:"mutationStrength"`
			SurvivalThreshold *float64 `json:"survivalThreshold"`
			BirthThreshold    *float64 `json:"birthThreshold"`
			EnergyDrain       *float64 `json:"energyDrain"`
			EnergyRecovery    *float64 `json:"energyRecovery"`
		}
		if err := decodeJSON(r, &req); err != nil {
			writeError(w, 400, err)
			return
		}
		c := s.engine.Config()
		if req.TargetTPS != nil {
			c.TargetTPS = *req.TargetTPS
		}
		if req.Workers != nil {
			c.Workers = *req.Workers
		}
		if req.MutationRate != nil {
			c.MutationRate = *req.MutationRate
		}
		if req.MutationStrength != nil {
			c.MutationStrength = *req.MutationStrength
		}
		if req.SurvivalThreshold != nil {
			c.SurvivalThreshold = *req.SurvivalThreshold
		}
		if req.BirthThreshold != nil {
			c.BirthThreshold = *req.BirthThreshold
		}
		if req.EnergyDrain != nil {
			c.EnergyDrain = *req.EnergyDrain
		}
		if req.EnergyRecovery != nil {
			c.EnergyRecovery = *req.EnergyRecovery
		}
		if err := s.engine.UpdateLiveConfig(c); err != nil {
			writeError(w, 400, err)
			return
		}
		writeJSON(w, 200, s.engine.Status())
	default:
		methodNotAllowed(w)
	}
}
func (s *Server) handleFrame(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		methodNotAllowed(w)
		return
	}
	w.Header().Set("Content-Type", "application/octet-stream")
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("X-Frame-Format", "NLF1")
	_, _ = w.Write(s.engine.Frame())
}
func (s *Server) handleCell(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		methodNotAllowed(w)
		return
	}
	idText := strings.TrimPrefix(r.URL.Path, "/api/cells/")
	id, err := strconv.Atoi(idText)
	if err != nil {
		writeError(w, 400, errors.New("cell id must be an integer"))
		return
	}
	cell, err := s.engine.Cell(id)
	if err != nil {
		writeError(w, 404, err)
		return
	}
	writeJSON(w, 200, cell)
}
func (s *Server) handleStart(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		methodNotAllowed(w)
		return
	}
	s.engine.Start()
	writeJSON(w, 200, s.engine.Status())
}
func (s *Server) handlePause(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		methodNotAllowed(w)
		return
	}
	s.engine.Pause()
	writeJSON(w, 200, s.engine.Status())
}
func (s *Server) handleStop(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		methodNotAllowed(w)
		return
	}
	path, err := s.engine.SaveCheckpoint(s.checkpointDir, "autosave")
	if err != nil {
		writeError(w, 500, err)
		return
	}
	writeJSON(w, 200, map[string]any{"ok": true, "checkpoint": path, "status": s.engine.Status()})
}

func (s *Server) handleStep(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		methodNotAllowed(w)
		return
	}
	if err := s.engine.Step(); err != nil {
		writeError(w, 500, err)
		return
	}
	writeJSON(w, 200, s.engine.Status())
}
func (s *Server) handleReset(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		methodNotAllowed(w)
		return
	}
	cfg := s.engine.Config()
	var req struct {
		Width          *int     `json:"width"`
		Height         *int     `json:"height"`
		InitialDensity *float64 `json:"initialDensity"`
		Seed           *int64   `json:"seed"`
	}
	if r.Body != nil && r.ContentLength != 0 {
		if err := decodeJSON(r, &req); err != nil {
			writeError(w, 400, err)
			return
		}
	}
	if req.Width != nil {
		cfg.Width = *req.Width
	}
	if req.Height != nil {
		cfg.Height = *req.Height
	}
	if req.InitialDensity != nil {
		cfg.InitialDensity = *req.InitialDensity
	}
	if req.Seed != nil {
		cfg.Seed = *req.Seed
	}
	if err := s.engine.Reset(cfg); err != nil {
		writeError(w, 400, err)
		return
	}
	writeJSON(w, 200, s.engine.Status())
}
func (s *Server) handleCheckpoints(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		methodNotAllowed(w)
		return
	}
	items, err := s.engine.ListCheckpoints(s.checkpointDir)
	if err != nil {
		writeError(w, 500, err)
		return
	}
	writeJSON(w, 200, map[string]any{"items": items})
}
func (s *Server) handleSaveCheckpoint(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		methodNotAllowed(w)
		return
	}
	var req struct {
		Name string `json:"name"`
	}
	if err := decodeJSON(r, &req); err != nil {
		writeError(w, 400, err)
		return
	}
	path, err := s.engine.SaveCheckpoint(s.checkpointDir, req.Name)
	if err != nil {
		writeError(w, 500, err)
		return
	}
	writeJSON(w, 200, map[string]any{"ok": true, "name": strings.TrimSuffix(path[strings.LastIndex(path, "/")+1:], ".nlc"), "file": path, "status": s.engine.Status()})
}
func (s *Server) handleLoadCheckpoint(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		methodNotAllowed(w)
		return
	}
	var req struct {
		Name string `json:"name"`
	}
	if err := decodeJSON(r, &req); err != nil {
		writeError(w, 400, err)
		return
	}
	if err := s.engine.LoadCheckpoint(s.checkpointDir, req.Name); err != nil {
		writeError(w, 400, err)
		return
	}
	writeJSON(w, 200, map[string]any{"ok": true, "status": s.engine.Status()})
}

func (s *Server) handleMetrics(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		methodNotAllowed(w)
		return
	}
	st := s.engine.Status()
	w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
	_, _ = fmt.Fprintf(w, "# HELP neural_life_generation Current generation number.\n# TYPE neural_life_generation gauge\nneural_life_generation %d\n", st.Generation)
	_, _ = fmt.Fprintf(w, "# HELP neural_life_alive_cells Number of living cells.\n# TYPE neural_life_alive_cells gauge\nneural_life_alive_cells %d\n", st.Alive)
	_, _ = fmt.Fprintf(w, "# HELP neural_life_cells_total Total cells in the grid.\n# TYPE neural_life_cells_total gauge\nneural_life_cells_total %d\n", st.Cells)
	_, _ = fmt.Fprintf(w, "# HELP neural_life_step_duration_seconds Duration of the last generation step.\n# TYPE neural_life_step_duration_seconds gauge\nneural_life_step_duration_seconds %f\n", st.LastStepMS/1000)
	_, _ = fmt.Fprintf(w, "# HELP neural_life_model_bytes Total bytes used by dense neural parameters.\n# TYPE neural_life_model_bytes gauge\nneural_life_model_bytes %d\n", st.TotalModelBytes)
	_, _ = fmt.Fprintf(w, "# HELP neural_life_running Whether the engine is running.\n# TYPE neural_life_running gauge\nneural_life_running %d\n", boolInt(st.Running))
	_, _ = fmt.Fprintf(w, "# HELP neural_life_actual_tps Observed completed generations per second, including scheduler wait time.\n# TYPE neural_life_actual_tps gauge\nneural_life_actual_tps %f\n", st.ActualTPS)
	_, _ = fmt.Fprintf(w, "# HELP neural_life_gpu_active Whether CUDA inference is active.\n# TYPE neural_life_gpu_active gauge\nneural_life_gpu_active %d\n", boolInt(st.Backend == "CUDA"))
}

func decodeJSON(r *http.Request, v any) error {
	defer r.Body.Close()
	d := json.NewDecoder(http.MaxBytesReader(nil, r.Body, 1<<20))
	d.DisallowUnknownFields()
	return d.Decode(v)
}
func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}
func writeError(w http.ResponseWriter, status int, err error) {
	writeJSON(w, status, map[string]any{"error": err.Error()})
}
func methodNotAllowed(w http.ResponseWriter) {
	w.Header().Set("Allow", "GET, POST")
	writeError(w, 405, errors.New("method not allowed"))
}
func boolInt(v bool) int {
	if v {
		return 1
	}
	return 0
}

// Keep an explicit reference to time in this package for the JSON checkpoint timestamp contract.
var _ = time.RFC3339
