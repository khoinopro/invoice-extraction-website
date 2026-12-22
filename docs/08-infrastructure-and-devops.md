# 08 — Infrastructure & DevOps

## Environments
| Env | Purpose | Notes |
|---|---|---|
| local | dev | docker-compose: web, api, redis, worker (CPU/small GPU), Supabase CLI local |
| staging | QA | Supabase staging project, 1 on-demand GPU worker |
| prod | users | Supabase prod, autoscaled GPU workers |

## Containers
- `web` (Node), `api` (python-slim), `worker-gpu` (CUDA base image + torch, unsloth, ultralytics, transformers), `redis`.
- Worker image excludes weights; pulls them at startup into a volume cache.

## GPU hosting options
| Option | Pros | Cons |
|---|---|---|
| Own GPU PC/server | cheapest for demo | uptime, networking |
| RunPod / Vast.ai | cheap on-demand | manual ops |
| Modal / Replicate | serverless, scale-to-zero | cold start, per-second cost |
| AWS g5 + S3 | enterprise | pricier |
Recommended MVP: one RunPod/own GPU running the worker; API + web on cheap hosting.

## Model weight management
- Store weights in a private bucket `models/{name}/{version}/`; record versions in a `model_registry` table.
- Large files (`model.bin` 500 MB, `best.pt` 137 MB) → Git LFS or never in git.

## CI/CD (GitHub Actions)
1. Lint + type-check (ruff, mypy, eslint, tsc).
2. Unit tests; integration test with a sample invoice on a tiny/mock adapter.
3. Build & push Docker images.
4. Deploy: web → Vercel, api/worker → host; run DB migrations (Supabase migrations).

## Monitoring
- Sentry (errors), Prometheus/Grafana or Logtail (metrics), GPU utilization alerts, queue-depth alert.
- Backups: Supabase PITR; storage lifecycle rules.
