CREATE TABLE IF NOT EXISTS history (
    id uuid PRIMARY KEY,
    doc_id uuid NOT NULL,
    doc_name text NOT NULL,
    ocr_results jsonb NOT NULL,
    created_at timestamp without time zone NOT NULL
);
