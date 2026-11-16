#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
command -v docker >/dev/null || { echo "Docker is required." >&2; exit 1; }
command -v kubectl >/dev/null || { echo "kubectl is required." >&2; exit 1; }
command -v k3s >/dev/null || { echo "Run this script on the K3s GPU worker aidev." >&2; exit 1; }

ENGINE_IMAGE="neural-life:0.3.0"
GPU_IMAGE="neural-life-gpu:0.3.0"

echo "[1/6] Running Go tests"
go test ./...

echo "[2/6] Building Go engine image: $ENGINE_IMAGE"
docker build -t "$ENGINE_IMAGE" .

echo "[3/6] Building CUDA/PyTorch sidecar image: $GPU_IMAGE"
docker build -f Dockerfile.gpu -t "$GPU_IMAGE" .

echo "[4/6] Importing images into K3s containerd"
docker save "$ENGINE_IMAGE" | sudo k3s ctr images import -
docker save "$GPU_IMAGE" | sudo k3s ctr images import -

echo "[5/6] Applying Kubernetes manifests"
kubectl label node aidev lab.role=compute --overwrite
kubectl apply -f deploy/k8s/namespace.yaml
kubectl apply -f deploy/k8s/pvc.yaml
kubectl apply -f deploy/k8s/deployment.yaml
kubectl apply -f deploy/k8s/service.yaml
if kubectl get crd servicemonitors.monitoring.coreos.com >/dev/null 2>&1; then
  kubectl apply -f deploy/k8s/servicemonitor.yaml
else
  echo "ServiceMonitor CRD missing; skipping monitoring object."
fi

echo "[6/6] Waiting for pod rollout"
kubectl -n life rollout status deployment/neural-life --timeout=600s
kubectl -n life get pods,svc,pvc -o wide

echo "UI: http://192.168.6.22:30090"
echo "GPU status: curl http://192.168.6.22:30090/api/status"
