-- 0003_job_stage.sql — Live stage progress column on public.jobs (Phase 2 tracing)

alter table public.jobs
    add column if not exists stage text;
