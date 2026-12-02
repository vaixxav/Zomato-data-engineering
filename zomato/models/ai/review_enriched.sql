{{ config(
    materialized='table',
    schema='ai',
    alias='review_enriched',
    tags=['ai']
) }}

-- Enriches each review with topic, sentiment and key issue.
-- Snowflake AI functions (AI_SENTIMENT / AI_CLASSIFY) are blocked on trial accounts,
-- so we match review text against a phrase lexicon (seeds/review_phrase_lexicon.csv).
-- Work is done on distinct comments (~300) and joined back to all reviews.

with comments as (
    select distinct comment
    from {{ ref('stg_reviews') }}
),

matches as (
    select
        c.comment,
        l.topic,
        l.polarity_score,
        nullif(l.key_issue, '') as key_issue,
        position(l.phrase in lower(c.comment)) as pos
    from comments c
    join {{ ref('review_phrase_lexicon') }} l
      on contains(lower(c.comment), l.phrase)
),

comment_enriched as (
    select
        comment,
        -- primary topic = first phrase mentioned
        min_by(topic, pos)                                   as topic,
        round(avg(polarity_score), 3)                        as sentiment_score,
        -- first complaint mentioned, if any
        min_by(key_issue, iff(key_issue is not null, pos, null)) as key_issue,
        count_if(polarity_score > 0) > 0
            and count_if(polarity_score < 0) > 0             as has_mixed_signals
    from matches
    group by comment
)

select
    r.review_id,
    coalesce(e.topic, 'other')                               as topic,
    case
        when e.has_mixed_signals              then 'mixed'
        when e.sentiment_score is null        then
            case when r.rating >= 4 then 'positive'
                 when r.rating <= 2 then 'negative'
                 else 'neutral' end
        when e.sentiment_score >=  0.25       then 'positive'
        when e.sentiment_score <= -0.25       then 'negative'
        else 'neutral'
    end                                                      as sentiment_label,
    -- fall back to star rating scaled to [-1, 1] when no phrase matched
    coalesce(e.sentiment_score, round((r.rating - 3) / 2, 3)) as sentiment_score,
    e.key_issue,
    iff(e.comment is null, 'rating_fallback', 'lexicon')     as enrichment_method
from {{ ref('stg_reviews') }} r
left join comment_enriched e using (comment)
