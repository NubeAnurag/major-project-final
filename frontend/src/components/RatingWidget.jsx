import { useMemo, useState } from 'react'
import { Send } from 'lucide-react'

const DECISION_COLOR = {
  approve:  { active: 'bg-emerald-500 text-white border-emerald-500', hover: 'hover:border-emerald-500/60 hover:text-emerald-400' },
  remove:   { active: 'bg-rose-500 text-white border-rose-500',    hover: 'hover:border-rose-500/60 hover:text-rose-400' },
  escalate: { active: 'bg-amber-500 text-white border-amber-500',  hover: 'hover:border-amber-500/60 hover:text-amber-400' },
}

const LABELS = {
  1:  'Terrible',
  2:  'Very Bad',
  3:  'Bad',
  4:  'Poor',
  5:  'Okay',
  6:  'Decent',
  7:  'Good',
  8:  'Great',
  9:  'Excellent',
  10: 'Perfect',
}

const SENTIMENT_LABELS = ['Positive', 'Negative', 'Neutral', 'Mixed']
const SENTIMENT_SUBCATEGORIES = [
  'Joy/Happiness', 'Love/Affection', 'Gratitude', 'Excitement', 'Pride', 'Admiration', 'Relief', 'Hope',
  'Anger', 'Sadness', 'Fear', 'Anxiety', 'Frustration', 'Disappointment', 'Jealousy', 'Disgust',
  'Informational', 'Opinion (balanced)', 'Statement/Factual', 'Query/Question',
  'Bittersweet', 'Conflicted', 'Sarcastic-positive', 'Sarcastic-negative',
]
const SAFETY_STATUS = ['Safe', 'Sensitive', 'Unsafe']
const SAFETY_CATEGORY = [
  'Clean', 'Harmless conversation', 'Casual/social', 'Mild profanity', 'Emotional distress',
  'Suggestive (non-explicit)', 'Controversial opinion', 'Hate speech', 'Harassment/Bullying',
  'Threat/Violence', 'Sexual explicit content', 'Self-harm/Suicide', 'Illegal activity', 'Extremism', 'Graphic content',
]
const SEVERITY_LABELS = ['None', 'Low', 'Medium', 'High', 'Critical']
const INTENTS = [
  'Affection/Love', 'Friendly conversation', 'Inform/Explain', 'Ask/Question', 'Humor/Joke',
  'Support/Encouragement', 'Appreciation/Praise', 'Criticism', 'Complaint', 'Sarcasm',
  'Provocation', 'Insult/Attack', 'Harassment', 'Threaten', 'Spread hate',
  'Manipulation', 'Encourage harm', 'Deception/Scam',
]

export default function RatingWidget({ decision, onSubmit, loading, verdict }) {
  const [rating,  setRating]  = useState(null)
  const [hovered, setHovered] = useState(null)
  const [comment, setComment] = useState('')
  const [recommendations, setRecommendations] = useState([])
  const [useExplicitTargets, setUseExplicitTargets] = useState(false)
  const [expected, setExpected] = useState({
    decision: '',
    sentiment_label: '',
    sentiment_subcategory: '',
    safety_status: '',
    safety_category: '',
    severity_label: '',
    intent: '',
  })

  const colors = DECISION_COLOR[decision] ?? DECISION_COLOR.escalate
  const display = hovered ?? rating
  const canSubmit = !!rating && !loading

  const suggestion = useMemo(() => {
    if (!verdict) return 'Set the expected taxonomy if the AI is wrong.'
    return `Current: ${verdict?.decision || '—'} / ${verdict?.safety?.status || '—'} / ${verdict?.severity_label || '—'}`
  }, [verdict])

  const RECOMMENDATION_OPTS = [
    'Too strict',
    'Too lenient',
    'Wrong policy category',
    'Severity too high',
    'Severity too low',
    'Good explanation',
    'Need clearer explanation',
  ]

  const toggleRecommendation = (value) => {
    setRecommendations((prev) =>
      prev.includes(value) ? prev.filter((x) => x !== value) : [...prev, value]
    )
  }

  const setExpectedField = (field, value) => {
    setExpected((prev) => ({ ...prev, [field]: value }))
  }

  return (
    <div className="animate-slide-up space-y-4">
      <div>
        <p className="text-xs font-semibold uppercase tracking-widest text-zinc-500 mb-3">
          How well did the AI do? (1–10)
        </p>

        {/* rating buttons */}
        <div className="flex gap-1.5">
          {Array.from({ length: 10 }, (_, i) => i + 1).map(n => {
            const isActive = rating === n
            const isHigh   = hovered ? n <= hovered : n <= (rating ?? 0)
            return (
              <button
                key={n}
                onClick={() => setRating(n)}
                onMouseEnter={() => setHovered(n)}
                onMouseLeave={() => setHovered(null)}
                className={`
                  flex-1 aspect-square rounded-lg border text-xs font-bold
                  transition-all duration-100
                  ${isHigh
                    ? `${colors.active} scale-105`
                    : `bg-zinc-800/60 border-zinc-700 text-zinc-500 ${colors.hover}`
                  }
                `}
              >
                {n}
              </button>
            )
          })}
        </div>

        {/* label */}
        {display && (
          <p className="text-xs text-zinc-500 mt-2 text-center animate-fade-in">
            {display}/10 — {LABELS[display]}
          </p>
        )}
      </div>

      <div className="rounded-xl border border-zinc-800 bg-zinc-900/40 p-3 space-y-3">
        <div className="flex items-center justify-between">
          <p className="text-xs font-semibold uppercase tracking-widest text-zinc-500">
            Explicit correction targets (strong training signal)
          </p>
          <button
            type="button"
            onClick={() => setUseExplicitTargets((v) => !v)}
            className={`text-[11px] px-2 py-1 rounded border ${useExplicitTargets
              ? 'border-indigo-400 text-indigo-200 bg-indigo-500/20'
              : 'border-zinc-700 text-zinc-400 bg-zinc-800/50'
            }`}
          >
            {useExplicitTargets ? 'Enabled' : 'Enable'}
          </button>
        </div>
        <p className="text-[11px] text-zinc-500">{suggestion}</p>
        {useExplicitTargets && (
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
            <select value={expected.decision} onChange={(e) => setExpectedField('decision', e.target.value)} className="bg-zinc-800 border border-zinc-700 rounded px-2 py-1.5 text-xs text-zinc-200">
              <option value="">Expected decision</option>
              <option value="approve">approve</option>
              <option value="escalate">escalate</option>
              <option value="remove">remove</option>
            </select>
            <select value={expected.severity_label} onChange={(e) => setExpectedField('severity_label', e.target.value)} className="bg-zinc-800 border border-zinc-700 rounded px-2 py-1.5 text-xs text-zinc-200">
              <option value="">Expected severity</option>
              {SEVERITY_LABELS.map((v) => <option key={v} value={v}>{v}</option>)}
            </select>
            <select value={expected.safety_status} onChange={(e) => setExpectedField('safety_status', e.target.value)} className="bg-zinc-800 border border-zinc-700 rounded px-2 py-1.5 text-xs text-zinc-200">
              <option value="">Expected safety status</option>
              {SAFETY_STATUS.map((v) => <option key={v} value={v}>{v}</option>)}
            </select>
            <select value={expected.safety_category} onChange={(e) => setExpectedField('safety_category', e.target.value)} className="bg-zinc-800 border border-zinc-700 rounded px-2 py-1.5 text-xs text-zinc-200">
              <option value="">Expected safety category</option>
              {SAFETY_CATEGORY.map((v) => <option key={v} value={v}>{v}</option>)}
            </select>
            <select value={expected.sentiment_label} onChange={(e) => setExpectedField('sentiment_label', e.target.value)} className="bg-zinc-800 border border-zinc-700 rounded px-2 py-1.5 text-xs text-zinc-200">
              <option value="">Expected sentiment label</option>
              {SENTIMENT_LABELS.map((v) => <option key={v} value={v}>{v}</option>)}
            </select>
            <select value={expected.sentiment_subcategory} onChange={(e) => setExpectedField('sentiment_subcategory', e.target.value)} className="bg-zinc-800 border border-zinc-700 rounded px-2 py-1.5 text-xs text-zinc-200">
              <option value="">Expected sentiment subcategory</option>
              {SENTIMENT_SUBCATEGORIES.map((v) => <option key={v} value={v}>{v}</option>)}
            </select>
            <select value={expected.intent} onChange={(e) => setExpectedField('intent', e.target.value)} className="sm:col-span-2 bg-zinc-800 border border-zinc-700 rounded px-2 py-1.5 text-xs text-zinc-200">
              <option value="">Expected intent</option>
              {INTENTS.map((v) => <option key={v} value={v}>{v}</option>)}
            </select>
          </div>
        )}
      </div>

      {/* comment */}
      <textarea
        rows={2}
        value={comment}
        onChange={e => setComment(e.target.value)}
        placeholder="Leave a comment on the AI's decision… (optional)"
        className="
          w-full bg-zinc-800/60 border border-zinc-700 rounded-xl px-4 py-3
          text-sm text-zinc-200 placeholder-zinc-600 resize-none
          focus:outline-none focus:border-indigo-500 transition-colors
        "
      />

      <div>
        <p className="text-xs font-semibold uppercase tracking-widest text-zinc-500 mb-2">
          Recommendation tags (one or more)
        </p>
        <div className="flex flex-wrap gap-2">
          {RECOMMENDATION_OPTS.map((opt) => {
            const active = recommendations.includes(opt)
            return (
              <button
                key={opt}
                type="button"
                onClick={() => toggleRecommendation(opt)}
                className={`px-2.5 py-1.5 rounded-lg text-xs border transition ${
                  active
                    ? 'bg-indigo-500/20 border-indigo-400 text-indigo-200'
                    : 'bg-zinc-800/60 border-zinc-700 text-zinc-400 hover:border-indigo-500/50'
                }`}
              >
                {opt}
              </button>
            )
          })}
        </div>
      </div>

      {/* submit */}
      <button
        disabled={!canSubmit}
        onClick={() =>
          onSubmit(rating, comment, recommendations, useExplicitTargets ? expected : null)
        }
        className="
          w-full flex items-center justify-center gap-2 py-3 rounded-xl
          bg-indigo-600 hover:bg-indigo-500 text-white font-semibold text-sm
          transition-all duration-200 disabled:opacity-35 disabled:cursor-not-allowed
          shadow-[0_0_20px_rgba(99,102,241,.2)]
        "
      >
        {loading
          ? <><span className="w-4 h-4 border-2 border-white/30 border-t-white rounded-full animate-spin" /> Submitting…</>
          : <><Send className="w-4 h-4" /> Submit Rating</>
        }
      </button>
    </div>
  )
}
