-- 0001_init.sql — Invoice Intelligence System schema + RLS + Storage policies
-- Matches docs/06-domain-model.md and docs/07-security-and-auth.md

create extension if not exists "pgcrypto";

-- 1. documents
create table if not exists public.documents (
    id uuid primary key default gen_random_uuid(),
    user_id uuid not null references auth.users(id) on delete cascade,
    filename text not null,
    storage_path text not null,
    page_count integer not null default 1 check (page_count >= 1),
    status text not null default 'queued'
        check (status in ('queued', 'processing', 'done', 'failed')),
    created_at timestamptz not null default now()
);

create index if not exists idx_documents_user_created
    on public.documents (user_id, created_at desc);

-- 2. pages
create table if not exists public.pages (
    id uuid primary key default gen_random_uuid(),
    document_id uuid not null references public.documents(id) on delete cascade,
    page_no integer not null check (page_no >= 1),
    image_path text not null,
    width integer not null check (width > 0),
    height integer not null check (height > 0),
    unique (document_id, page_no)
);

-- 3. jobs
create table if not exists public.jobs (
    id uuid primary key default gen_random_uuid(),
    document_id uuid not null references public.documents(id) on delete cascade,
    model text not null check (model in ('gemma4', 'qwen3vl', 'layoutlmv3', 'yolov8x')),
    model_version text not null,
    status text not null default 'queued'
        check (status in ('queued', 'processing', 'done', 'failed')),
    error text,
    started_at timestamptz,
    finished_at timestamptz,
    latency_ms integer check (latency_ms is null or latency_ms >= 0),
    created_at timestamptz not null default now()
);

create index if not exists idx_jobs_document on public.jobs (document_id, created_at desc);

-- 4. extraction_results
create table if not exists public.extraction_results (
    id uuid primary key default gen_random_uuid(),
    job_id uuid not null unique references public.jobs(id) on delete cascade,
    raw_output jsonb not null default '{}'::jsonb,
    final_json jsonb not null default '{}'::jsonb,
    warnings jsonb not null default '[]'::jsonb,
    overlay_path text,
    created_at timestamptz not null default now()
);

-- 5. fields (18 canonical general fields)
create table if not exists public.fields (
    id uuid primary key default gen_random_uuid(),
    result_id uuid not null references public.extraction_results(id) on delete cascade,
    label text not null check (label in (
        'date_due', 'date_issue', 'purchase_order_id', 'document_id', 'terms',
        'tax_amount', 'sender_vat_id', 'tax_name', 'amount_due', 'amount_total_tax',
        'amount_total_base', 'recipient_delivery_address', 'recipient_delivery_name',
        'recipient_address', 'recipient_name', 'vendor_phone', 'sender_address',
        'sender_name'
    )),
    text text not null,
    normalized_value text,
    page_no integer not null default 1 check (page_no >= 1),
    bbox jsonb,
    confidence real check (confidence is null or (confidence >= 0 and confidence <= 1)),
    verified boolean not null default false
);

create index if not exists idx_fields_result on public.fields (result_id);

-- 6. line_items (6 canonical line-item fields per row)
create table if not exists public.line_items (
    id uuid primary key default gen_random_uuid(),
    result_id uuid not null references public.extraction_results(id) on delete cascade,
    row_no integer not null check (row_no >= 1),
    page_no integer not null default 1 check (page_no >= 1),
    item_code text,
    item_description text,
    item_quantity text,
    item_uom text,
    item_amount text,
    item_amount_total text,
    bbox jsonb,
    unique (result_id, row_no)
);

-- 7. corrections (human-in-the-loop feedback)
create table if not exists public.corrections (
    id uuid primary key default gen_random_uuid(),
    field_id uuid not null references public.fields(id) on delete cascade,
    old_value text,
    new_value text not null,
    user_id uuid not null references auth.users(id) on delete cascade,
    created_at timestamptz not null default now()
);

-- 8. model_registry (tracks deployed fine-tuned weight versions)
create table if not exists public.model_registry (
    id uuid primary key default gen_random_uuid(),
    model text not null check (model in ('gemma4', 'qwen3vl', 'layoutlmv3', 'yolov8x')),
    version text not null,
    storage_uri text not null,
    active boolean not null default true,
    created_at timestamptz not null default now(),
    unique (model, version)
);

-- ============================================================
-- Row-Level Security (RLS) — every user sees only their data
-- ============================================================
alter table public.documents enable row level security;
alter table public.pages enable row level security;
alter table public.jobs enable row level security;
alter table public.extraction_results enable row level security;
alter table public.fields enable row level security;
alter table public.line_items enable row level security;
alter table public.corrections enable row level security;
alter table public.model_registry enable row level security;

-- Grant authenticated role access (enforced by RLS below)
grant usage on schema public to authenticated;
grant select, insert, update, delete on
    public.documents,
    public.pages,
    public.jobs,
    public.extraction_results,
    public.fields,
    public.line_items,
    public.corrections
to authenticated;
grant select on public.model_registry to authenticated;

-- documents: direct ownership
create policy "documents_owner_all" on public.documents
    for all to authenticated
    using (user_id = auth.uid())
    with check (user_id = auth.uid());

-- pages: via parent document
create policy "pages_owner_all" on public.pages
    for all to authenticated
    using (
        exists (
            select 1 from public.documents d
            where d.id = pages.document_id and d.user_id = auth.uid()
        )
    )
    with check (
        exists (
            select 1 from public.documents d
            where d.id = pages.document_id and d.user_id = auth.uid()
        )
    );

-- jobs: via parent document
create policy "jobs_owner_all" on public.jobs
    for all to authenticated
    using (
        exists (
            select 1 from public.documents d
            where d.id = jobs.document_id and d.user_id = auth.uid()
        )
    )
    with check (
        exists (
            select 1 from public.documents d
            where d.id = jobs.document_id and d.user_id = auth.uid()
        )
    );

-- extraction_results: via job -> document
create policy "results_owner_select" on public.extraction_results
    for select to authenticated
    using (
        exists (
            select 1 from public.jobs j
            join public.documents d on d.id = j.document_id
            where j.id = extraction_results.job_id and d.user_id = auth.uid()
        )
    );

-- fields: via result -> job -> document
create policy "fields_owner_select_update" on public.fields
    for select to authenticated
    using (
        exists (
            select 1 from public.extraction_results r
            join public.jobs j on j.id = r.job_id
            join public.documents d on d.id = j.document_id
            where r.id = fields.result_id and d.user_id = auth.uid()
        )
    );

create policy "fields_owner_update" on public.fields
    for update to authenticated
    using (
        exists (
            select 1 from public.extraction_results r
            join public.jobs j on j.id = r.job_id
            join public.documents d on d.id = j.document_id
            where r.id = fields.result_id and d.user_id = auth.uid()
        )
    );

-- line_items: via result -> job -> document
create policy "line_items_owner_select" on public.line_items
    for select to authenticated
    using (
        exists (
            select 1 from public.extraction_results r
            join public.jobs j on j.id = r.job_id
            join public.documents d on d.id = j.document_id
            where r.id = line_items.result_id and d.user_id = auth.uid()
        )
    );

-- corrections: direct ownership
create policy "corrections_owner_all" on public.corrections
    for all to authenticated
    using (user_id = auth.uid())
    with check (user_id = auth.uid());

-- model_registry: read-only for authenticated users
create policy "model_registry_read" on public.model_registry
    for select to authenticated
    using (true);

-- ============================================================
-- Private Storage bucket: invoices/{user_id}/{document_id}/...
-- ============================================================
insert into storage.buckets (id, name, public, file_size_limit, allowed_mime_types)
values (
    'invoices',
    'invoices',
    false,
    20971520, -- 20 MB (FR-1.1)
    array['application/pdf', 'image/png', 'image/jpeg']
)
on conflict (id) do nothing;

create policy "invoices_storage_owner_all" on storage.objects
    for all to authenticated
    using (
        bucket_id = 'invoices'
        and (storage.foldername(name))[1] = auth.uid()::text
    )
    with check (
        bucket_id = 'invoices'
        and (storage.foldername(name))[1] = auth.uid()::text
    );
