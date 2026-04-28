import { CheckCircle2, XCircle, AlertCircle, Bot } from 'lucide-react'

const CONFIG = {
  approve: {
    label:  'APPROVED',
    Icon:   CheckCircle2,
    ring:   'border-emerald-500/40',
    glow:   'shadow-[0_0_40px_rgba(16,185,129,.18)]',
    badge:  'bg-emerald-500 text-white',
    text:   'text-emerald-400',
    bar:    'bg-emerald-500',
    dim:    'bg-emerald-500/10',
  },
  remove: {
    label:  'REMOVED',
    Icon:   XCircle,
    ring:   'border-rose-500/40',
    glow:   'shadow-[0_0_40px_rgba(244,63,94,.18)]',
    badge:  'bg-rose-500 text-white',
    text:   'text-rose-400',
    bar:    'bg-rose-500',
    dim:    'bg-rose-500/10',
  },
  escalate: {
    label:  'ESCALATED',
    Icon:   AlertCircle,
    ring:   'border-amber-500/40',
    glow:   'shadow-[0_0_40px_rgba(245,158,11,.18)]',
    badge:  'bg-amber-500 text-white',
    text:   'text-amber-400',
    bar:    'bg-amber-500',
    dim:    'bg-amber-500/10',
  },
}

const SEVERITY_TAG_COLOR = {
  None:     'bg-zinc-700/40 text-zinc-300 border-zinc-600/40',
  Low:      'bg-sky-500/10 text-sky-300 border-sky-500/30',
  Medium:   'bg-amber-500/10 text-amber-300 border-amber-500/30',
  High:     'bg-rose-500/10 text-rose-300 border-rose-500/30',
  Critical: 'bg-rose-500/20 text-rose-200 border-rose-500/50',
}

const SAFETY_STATUS_COLOR = {
  Safe:      'bg-emerald-500/10 text-emerald-300 border-emerald-500/30',
  Sensitive: 'bg-amber-500/10 text-amber-300 border-amber-500/30',
  Unsafe:    'bg-rose-500/10 text-rose-300 border-rose-500/30',
}

const SENTIMENT_COLOR = {
  Positive: 'bg-emerald-500/10 text-emerald-300 border-emerald-500/30',
  Negative: 'bg-rose-500/10 text-rose-300 border-rose-500/30',
  Neutral:  'bg-zinc-700/40 text-zinc-300 border-zinc-600/40',
  Mixed:    'bg-indigo-500/10 text-indigo-300 border-indigo-500/30',
}

function Pill({ className = '', children }) {
  return (
    <span className={`text-[11px] font-semibold px-2.5 py-1 rounded-lg border ${className}`}>
      {children}
    </span>
  )
}

function Field({ label, value, accent = 'text-zinc-200' }) {
  return (
    <div className="flex items-center justify-between gap-3 text-xs">
      <span className="text-zinc-500">{label}</span>
      <span className={`font-medium tabular-nums ${accent}`}>{value || '—'}</span>
    </div>
  )
}

export default function AIVerdict({ verdict }) {
  if (!verdict) return null
  const {
    decision,
    confidence,
    explanation,
    model,
    sentiment,
    safety,
    severity_label,
    intent,
  } = verdict
  const c = CONFIG[decision] ?? CONFIG.escalate

  const sentimentLabel    = sentiment?.label || 'Neutral'
  const sentimentSub      = sentiment?.subcategory || '—'
  const safetyStatus      = safety?.status || 'Safe'
  const safetyCategory    = safety?.category || 'Clean'
  const severityDisplay   = severity_label || (verdict.severity ? verdict.severity[0].toUpperCase() + verdict.severity.slice(1) : 'None')
  const intentDisplay     = intent || '—'
  const confidencePct     = Math.round((Number(confidence) || 0) * 100)

  return (
    <div className={`rounded-2xl border ${c.ring} ${c.glow} ${c.dim} p-6 animate-slide-up`}>
      {/* model tag */}
      <div className="flex items-center gap-1.5 mb-5">
        <Bot className="w-3.5 h-3.5 text-zinc-500" />
        <span className="text-[11px] text-zinc-500 font-mono">{model ?? 'gpt-4o'}</span>
      </div>

      {/* big decision badge */}
      <div className="flex items-center gap-3 mb-5">
        <span className={`inline-flex items-center gap-2 px-4 py-2 rounded-xl text-sm font-bold tracking-wide ${c.badge}`}>
          <c.Icon className="w-4 h-4" />
          {c.label}
        </span>
      </div>

      {/* taxonomy pills */}
      <div className="flex flex-wrap gap-2 mb-5">
        <Pill className={SENTIMENT_COLOR[sentimentLabel] || SENTIMENT_COLOR.Neutral}>
          {sentimentLabel}
          <span className="ml-1 text-zinc-400 font-normal">· {sentimentSub}</span>
        </Pill>
        <Pill className={SAFETY_STATUS_COLOR[safetyStatus] || SAFETY_STATUS_COLOR.Safe}>
          {safetyStatus}
          <span className="ml-1 text-zinc-400 font-normal">· {safetyCategory}</span>
        </Pill>
        <Pill className={SEVERITY_TAG_COLOR[severityDisplay] || SEVERITY_TAG_COLOR.Low}>
          severity · {severityDisplay}
        </Pill>
        <Pill className="bg-zinc-800 text-zinc-300 border-zinc-700">
          intent · {intentDisplay}
        </Pill>
      </div>

      {/* structured field grid */}
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-x-6 gap-y-2 mb-5">
        <Field label="Sentiment label" value={sentimentLabel} />
        <Field label="Sentiment subcategory" value={sentimentSub} />
        <Field label="Safety status" value={safetyStatus} />
        <Field label="Safety category" value={safetyCategory} />
        <Field label="Severity" value={severityDisplay} />
        <Field label="Intent" value={intentDisplay} />
      </div>

      {/* confidence bar */}
      <div className="mb-5">
        <div className="flex justify-between text-xs mb-1.5">
          <span className="text-zinc-500">Confidence</span>
          <span className={`font-bold tabular-nums ${c.text}`}>{confidencePct}%</span>
        </div>
        <div className="h-2 bg-zinc-800 rounded-full overflow-hidden">
          <div
            className={`h-full rounded-full score-fill ${c.bar}`}
            style={{ width: `${confidencePct}%` }}
          />
        </div>
      </div>

      {/* explanation */}
      {explanation && (
        <div className="border-t border-zinc-700/50 pt-4">
          <p className="text-xs text-zinc-500 mb-1">AI Reasoning</p>
          <p className="text-sm text-zinc-200 leading-relaxed">"{explanation}"</p>
        </div>
      )}
    </div>
  )
}
