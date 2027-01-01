-- KPI-X warehouse schema (DuckDB dialect; portable to Postgres/Snowflake with minor type changes)
-- Design: star-ish. Dimensions: dates, regions, products, customers, marketing_campaigns.
-- Facts: transactions, sessions, events, marketing_spend, support_tickets, subscriptions, experiment_events.
-- Customers without a subscription row are on the Free tier (no 'Free' product row on purpose).

CREATE TABLE regions (
    region_id     SMALLINT PRIMARY KEY,
    country_code  VARCHAR(2)  NOT NULL UNIQUE,
    country_name  VARCHAR     NOT NULL,
    market        VARCHAR     NOT NULL CHECK (market IN ('NA','EMEA','APAC','LATAM')),
    price_index   DECIMAL(4,2) NOT NULL          -- local purchasing-power price multiplier
);

CREATE TABLE dates (
    date_id      DATE PRIMARY KEY,
    year         SMALLINT NOT NULL,
    quarter      SMALLINT NOT NULL,
    month        SMALLINT NOT NULL,
    week_of_year SMALLINT NOT NULL,
    day_of_week  SMALLINT NOT NULL,              -- 0=Mon
    is_weekend   BOOLEAN  NOT NULL,
    is_holiday_period BOOLEAN NOT NULL           -- global year-end slowdown (Dec 20 - Jan 2)
);

CREATE TABLE products (
    product_id    SMALLINT PRIMARY KEY,
    product_name  VARCHAR NOT NULL,
    product_type  VARCHAR NOT NULL CHECK (product_type IN ('plan','addon')),
    unit_price    DECIMAL(8,2) NOT NULL,         -- plans: per seat / month; add-ons: flat / month (USD, before price_index)
    cogs_pct      DECIMAL(4,3) NOT NULL,
    launch_date   DATE NOT NULL
);

CREATE TABLE marketing_campaigns (
    campaign_id   INTEGER PRIMARY KEY,
    campaign_name VARCHAR NOT NULL,
    channel       VARCHAR NOT NULL CHECK (channel IN ('paid_search','paid_social','email','partnerships')),
    region_id     SMALLINT REFERENCES regions(region_id),   -- NULL = global
    start_date    DATE NOT NULL,
    end_date      DATE NOT NULL,
    objective     VARCHAR NOT NULL,
    CHECK (end_date >= start_date)
);

CREATE TABLE marketing_spend (
    campaign_id   INTEGER  NOT NULL REFERENCES marketing_campaigns(campaign_id),
    spend_date    DATE     NOT NULL REFERENCES dates(date_id),
    spend_usd     DECIMAL(12,2) NOT NULL CHECK (spend_usd >= 0),
    impressions   INTEGER  CHECK (impressions IS NULL OR impressions >= 0),                                  -- NULL = missing at source (never imputed)
    clicks        INTEGER  NOT NULL CHECK (clicks >= 0),
    PRIMARY KEY (campaign_id, spend_date)
);

CREATE TABLE customers (
    customer_id      INTEGER PRIMARY KEY,
    signup_date      DATE      NOT NULL REFERENCES dates(date_id),
    signup_ts        TIMESTAMP NOT NULL,
    region_id        SMALLINT  NOT NULL REFERENCES regions(region_id),
    segment          VARCHAR   NOT NULL CHECK (segment IN ('Consumer','SMB','Mid-Market','Enterprise')),
    acquisition_channel VARCHAR NOT NULL,
    acquisition_campaign_id INTEGER REFERENCES marketing_campaigns(campaign_id),  -- NULL for organic/direct/referral
    primary_device   VARCHAR   NOT NULL CHECK (primary_device IN ('desktop','mobile','tablet')),
    company_size     INTEGER                                   -- employees; NULL for Consumer or unknown
);

CREATE TABLE subscriptions (
    subscription_id BIGINT PRIMARY KEY,
    customer_id     INTEGER NOT NULL REFERENCES customers(customer_id),
    product_id      SMALLINT NOT NULL REFERENCES products(product_id),   -- plan only
    start_date      DATE NOT NULL REFERENCES dates(date_id),
    end_date        DATE,                                              -- NULL = active
    billing_cycle   VARCHAR NOT NULL CHECK (billing_cycle IN ('monthly','annual')),
    seats           SMALLINT NOT NULL CHECK (seats > 0),
    mrr_usd         DECIMAL(12,2) NOT NULL CHECK (mrr_usd > 0),
    status          VARCHAR NOT NULL CHECK (status IN ('active','cancelled')),
    cancel_reason   VARCHAR,
    CHECK (end_date IS NULL OR end_date > start_date)
);

CREATE TABLE transactions (
    transaction_id  BIGINT PRIMARY KEY,
    customer_id     INTEGER NOT NULL REFERENCES customers(customer_id),
    subscription_id BIGINT  NOT NULL REFERENCES subscriptions(subscription_id),
    product_id      SMALLINT NOT NULL REFERENCES products(product_id),
    txn_ts          TIMESTAMP NOT NULL,
    txn_date        DATE NOT NULL REFERENCES dates(date_id),
    txn_type        VARCHAR NOT NULL CHECK (txn_type IN ('new','renewal','addon')),
    amount_usd      DECIMAL(12,2) NOT NULL CHECK (amount_usd > 0),
    cogs_usd        DECIMAL(12,2) NOT NULL CHECK (cogs_usd >= 0),
    status          VARCHAR NOT NULL CHECK (status IN ('succeeded','failed','refunded'))
);

CREATE TABLE sessions (
    session_id    BIGINT PRIMARY KEY,
    visitor_id    BIGINT NOT NULL,
    customer_id   INTEGER REFERENCES customers(customer_id),      -- NULL = anonymous visit
    session_ts    TIMESTAMP NOT NULL,
    session_date  DATE NOT NULL REFERENCES dates(date_id),
    session_type  VARCHAR NOT NULL CHECK (session_type IN ('acquisition','onboarding','product','conversion')),
    duration_sec  INTEGER CHECK (duration_sec IS NULL OR (duration_sec > 0 AND duration_sec <= 86400)),   -- NULL = invalid duration repaired by the DQ pipeline (the visit itself is real)
    device        VARCHAR CHECK (device IN ('desktop','mobile','tablet')),   -- nullable (tracking loss)
    channel       VARCHAR,
    campaign_id   INTEGER REFERENCES marketing_campaigns(campaign_id),
    region_id     SMALLINT REFERENCES regions(region_id)
);

CREATE TABLE events (
    event_id      BIGINT PRIMARY KEY,
    session_id    BIGINT NOT NULL REFERENCES sessions(session_id),
    customer_id   INTEGER NOT NULL REFERENCES customers(customer_id),
    event_ts      TIMESTAMP NOT NULL,
    event_name    VARCHAR NOT NULL CHECK (event_name IN
                  ('project_created','invite_sent','feature_used','upgrade_viewed','checkout_started')),
    feature_name  VARCHAR                                          -- only for feature_used
);

CREATE TABLE support_tickets (
    ticket_id     BIGINT PRIMARY KEY,
    customer_id   INTEGER NOT NULL REFERENCES customers(customer_id),
    created_ts    TIMESTAMP NOT NULL,
    resolved_ts   TIMESTAMP,
    category      VARCHAR NOT NULL,
    priority      VARCHAR NOT NULL CHECK (priority IN ('low','medium','high')),
    csat          SMALLINT CHECK (csat BETWEEN 1 AND 5),
    CHECK (resolved_ts IS NULL OR resolved_ts >= created_ts)
);

CREATE TABLE experiments (
    experiment_id   SMALLINT PRIMARY KEY,
    experiment_name VARCHAR NOT NULL,
    hypothesis      VARCHAR NOT NULL,
    primary_metric  VARCHAR NOT NULL CHECK (primary_metric IN ('activation_7d','paid_conversion_30d')),
    start_date      DATE NOT NULL,
    end_date        DATE NOT NULL,
    traffic_pct     DECIMAL(3,2) NOT NULL,
    planned_split   DECIMAL(3,2) NOT NULL         -- planned share in treatment
);

-- One row per enrolled customer: assignment + primary-metric outcome (outcome joined at generation time;
-- in production assignment and outcome would be separate event streams).
CREATE TABLE experiment_events (
    experiment_id SMALLINT NOT NULL REFERENCES experiments(experiment_id),
    customer_id   INTEGER  NOT NULL REFERENCES customers(customer_id),
    variant       VARCHAR  NOT NULL CHECK (variant IN ('control','treatment')),
    assigned_ts   TIMESTAMP NOT NULL,
    converted     BOOLEAN  NOT NULL,              -- primary metric outcome
    revenue_30d_usd DECIMAL(12,2) NOT NULL,
    PRIMARY KEY (experiment_id, customer_id)
);

-- Indexes (PK/UNIQUE columns are already indexed by their constraints)
CREATE INDEX ix_txn_date_status   ON transactions(txn_date, status);
CREATE INDEX ix_txn_customer      ON transactions(customer_id);
CREATE INDEX ix_sessions_date     ON sessions(session_date);
CREATE INDEX ix_sessions_customer ON sessions(customer_id);
CREATE INDEX ix_events_customer   ON events(customer_id, event_ts);
CREATE INDEX ix_events_session    ON events(session_id);
CREATE INDEX ix_cust_signup       ON customers(signup_date);
CREATE INDEX ix_subs_customer     ON subscriptions(customer_id);
CREATE INDEX ix_tickets_customer  ON support_tickets(customer_id);
