/**
 * EU PII desktop page. Backend: dashboard/plugin_api.py via ctx.rest
 * (the host prefixes /api/plugins/eu-pii). No pane — the page is the surface.
 *
 * TabsContent is not exported by this app's SDK, so the active tab body is
 * rendered next to Tabs / TabsList / TabsTrigger.
 *
 * Settings is the first tab. Fields come from GET /settings (`defs`, otherwise
 * the types of `current`). Each Save posts one {key, value} to POST /settings.
 */
import {
  ROUTES_AREA,
  SIDEBAR_NAV_AREA,
  Badge,
  Button,
  ConfirmDialog,
  EmptyState,
  ErrorState,
  ScrollArea,
  SegmentedControl,
  Skeleton,
  Switch,
  Tabs,
  TabsList,
  TabsTrigger,
  queryClient,
  useMutation,
  useQuery
} from '@hermes/plugin-sdk'
import { useState } from 'react'
import { jsx, jsxs } from 'react/jsx-runtime'

const VERDICTS = [
  { id: 'all', label: 'all' },
  { id: 'block', label: 'block' },
  { id: 'route_local', label: 'route_local' },
  { id: 'mask_and_forward', label: 'mask_and_forward' },
  { id: 'allow', label: 'allow' }
]

const TONE = {
  never: 'var(--ui-red)',
  block: 'var(--ui-red)',
  review: 'var(--ui-yellow)',
  route_local: 'var(--ui-yellow)',
  allow: 'var(--ui-green)',
  mask_and_forward: 'var(--ui-accent)'
}

const CELL = {
  textAlign: 'left',
  padding: '0.4rem 0.45rem',
  borderBottom: '1px solid var(--ui-stroke-secondary)',
  verticalAlign: 'top',
  fontSize: '12px',
  color: 'var(--ui-text-primary)'
}

const HEAD = { ...CELL, color: 'var(--ui-text-secondary)', fontWeight: 600 }

const PAGE = {
  height: '100%',
  minHeight: 0,
  display: 'flex',
  flexDirection: 'column',
  gap: '0.75rem',
  padding: '1.25rem 1.5rem',
  boxSizing: 'border-box',
  color: 'var(--ui-text-primary)',
  overflow: 'auto'
}

const INPUT = {
  width: '100%',
  boxSizing: 'border-box',
  padding: '0.4rem 0.55rem',
  border: '1px solid var(--ui-stroke-secondary)',
  borderRadius: '6px',
  background: 'transparent',
  color: 'var(--ui-text-primary)',
  font: 'inherit',
  fontSize: '13px'
}

const AREA = {
  ...INPUT,
  minHeight: '5.5rem',
  resize: 'vertical',
  fontFamily: 'ui-monospace, SFMono-Regular, Menlo, monospace'
}

const HINT = { margin: 0, color: 'var(--ui-text-secondary)', fontSize: '12px' }

const CARD = {
  display: 'grid',
  gap: '0.4rem',
  padding: '0.75rem 0.85rem',
  border: '1px solid var(--ui-stroke-secondary)',
  borderRadius: '8px'
}

let rest = null

function bindApi(fn) {
  rest = fn
}

function api(path, options) {
  if (!rest) throw new Error('eu-pii backend not bound')
  return rest(path, options || {})
}

function readHttp(error) {
  const message = String((error && error.message) || error || '')
  let status = Number(error && (error.statusCode || error.status)) || 0
  if (!status) {
    const match = /^(\d{3}):/.exec(message)
    if (match) status = Number(match[1])
  }
  let body = {}
  const start = message.indexOf('{')
  if (start >= 0) {
    try {
      const parsed = JSON.parse(message.slice(start))
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) body = parsed
    } catch (ignored) {
      body = {}
    }
  }
  return { status, body, message }
}

function failText(error) {
  const body = readHttp(error).body || {}
  if (typeof body.error === 'string' && body.error) return body.error
  if (typeof body.reason === 'string' && body.reason) return body.reason
  if (typeof body.detail === 'string' && body.detail) return body.detail
  return 'The eu-pii backend did not answer.'
}

function denyText(error) {
  const body = readHttp(error).body || {}
  if (typeof body.reason === 'string' && body.reason) return body.reason
  if (typeof body.error === 'string' && body.error) return body.error
  return 'Not allowed'
}

function cell(value) {
  if (value === undefined || value === null || typeof value === 'object') return ''
  return String(value)
}

function classesText(value) {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return ''
  return Object.keys(value).map((key) => key + ' ' + value[key]).join(', ')
}

function observedText(row) {
  if (!row || typeof row !== 'object') return ''
  if (row.observed !== undefined && row.observed !== null && typeof row.observed !== 'object') return String(row.observed)
  if (row.observed_placeholders !== undefined && row.observed_placeholders !== null && typeof row.observed_placeholders !== 'object') {
    return String(row.observed_placeholders)
  }
  return ''
}

function tone(name) {
  const color = TONE[name] || 'var(--ui-text-secondary)'
  return {
    color,
    background: 'color-mix(in srgb, ' + color + ' 16%, transparent)'
  }
}

function Loading() {
  return jsxs('div', {
    style: { display: 'grid', gap: '0.5rem' },
    children: [
      jsx(Skeleton, { style: { height: '2rem', width: '100%' } }),
      jsx(Skeleton, { style: { height: '2rem', width: '100%' } }),
      jsx(Skeleton, { style: { height: '2rem', width: '100%' } })
    ]
  })
}

function Failed({ title, error }) {
  return jsx(ErrorState, { title, description: failText(error) })
}

function table(headers, rows) {
  return jsx(ScrollArea, {
    children: jsxs('table', {
      style: { width: '100%', borderCollapse: 'collapse', minWidth: '40rem' },
      children: [
        jsx('thead', { children: jsx('tr', { children: headers.map((name) => jsx('th', { key: name, style: HEAD, children: name })) }) }),
        jsx('tbody', { children: rows })
      ]
    })
  })
}

function receiptPath(verdict) {
  if (!verdict || verdict === 'all') return '/receipts?limit=200'
  return '/receipts?limit=200&verdict=' + encodeURIComponent(verdict)
}

function ReceiptsTab() {
  const [verdict, setVerdict] = useState('all')
  const query = useQuery({
    queryKey: ['eu-pii', 'receipts', verdict],
    queryFn: () => api(receiptPath(verdict)),
    refetchInterval: 5000
  })
  const rows = (query.data && query.data.receipts) || []
  let body
  if (query.isLoading) body = jsx(Loading, {})
  else if (query.isError && !query.data) body = jsx(Failed, { title: 'Receipts unavailable', error: query.error })
  else if (!rows.length) {
    body = jsx(EmptyState, {
      title: 'No receipts',
      description: verdict === 'all'
        ? 'Scanned calls will show up here.'
        : 'No receipts with verdict ' + verdict + '.'
    })
  } else {
    body = table(
      ['time', 'verdict', 'rule_id', 'tool_name', 'classes', 'placeholders', 'latency_ms'],
      rows.map((row, index) => jsx('tr', {
        key: String(row.receipt_id || index),
        children: [
          jsx('td', { style: CELL, children: cell(row.ts) }),
          jsx('td', { style: CELL, children: jsx(Badge, { variant: 'outline', style: tone(row.verdict), children: cell(row.verdict) }) }),
          jsx('td', { style: CELL, children: cell(row.rule_id) }),
          jsx('td', { style: CELL, children: cell(row.tool_name) }),
          jsx('td', { style: CELL, children: classesText(row.entity_classes) }),
          jsx('td', { style: CELL, children: cell(row.placeholders) }),
          jsx('td', { style: CELL, children: cell(row.latency_ms) })
        ]
      }))
    )
  }
  return jsxs('div', {
    style: { display: 'grid', gap: '0.75rem' },
    children: [
      jsx(SegmentedControl, { options: VERDICTS, value: verdict, onChange: setVerdict, sizing: 'content' }),
      body
    ]
  })
}

function VaultTab() {
  const [selected, setSelected] = useState('')
  const [reveal, setReveal] = useState(false)
  const [purgeAsk, setPurgeAsk] = useState(null)
  const sessions = useQuery({
    queryKey: ['eu-pii', 'vault', 'sessions'],
    queryFn: () => api('/vault'),
    refetchInterval: 5000
  })
  const entries = useQuery({
    queryKey: ['eu-pii', 'vault', 'entries', selected, reveal ? 1 : 0],
    queryFn: () => api('/vault/' + encodeURIComponent(selected) + (reveal ? '?reveal=1' : '')),
    enabled: selected !== '',
    refetchInterval: 5000
  })
  const purgeMutation = useMutation({
    mutationFn: (session) => api('/vault/purge', { method: 'POST', body: { session } }),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ['eu-pii', 'vault'] })
  })
  const data = sessions.data || {}
  const sessionRows = data.sessions || []
  let main
  if (sessions.isLoading) main = jsx(Loading, {})
  else if (sessions.isError && !sessions.data) main = jsx(Failed, { title: 'Vault unavailable', error: sessions.error })
  else if (!sessionRows.length) {
    main = jsx(EmptyState, {
      title: 'No sessions',
      description: 'Placeholder maps appear after the gate masks a value.'
    })
  } else {
    const entryRows = (entries.data && entries.data.entries) || []
    let detail
    if (!selected) {
      detail = jsx(EmptyState, {
        title: 'No session selected',
        description: 'Choose a session to see its placeholders.'
      })
    } else if (entries.isLoading) detail = jsx(Loading, {})
    else if (entries.isError && !entries.data) detail = jsx(Failed, { title: 'Entries unavailable', error: entries.error })
    else if (!entryRows.length) {
      detail = jsx(EmptyState, {
        title: 'No entries',
        description: 'This session has no stored placeholders.'
      })
    } else {
      detail = table(
        ['token', 'value'],
        entryRows.map((pair, index) => jsx('tr', {
          key: String((pair && pair[0]) || index),
          children: [
            jsx('td', { style: CELL, children: cell(pair && pair[0]) }),
            jsx('td', { style: CELL, children: cell(pair && pair[1]) })
          ]
        }))
      )
    }
    main = jsxs('div', {
      style: { display: 'grid', gap: '0.75rem' },
      children: [
        jsx('div', {
          style: { display: 'flex', flexWrap: 'wrap', gap: '0.4rem' },
          children: sessionRows.map((row) => {
            const id = cell(row.session_id)
            const active = id === selected
            return jsx(Button, {
              key: id || 'session',
              type: 'button',
              variant: active ? 'secondary' : 'outline',
              onClick: () => {
                setSelected(id)
                setReveal(false)
              },
              children: id + ' · ' + cell(row.entries) + ' entries'
            })
          })
        }),
        selected ? jsxs('div', {
          style: { display: 'flex', flexWrap: 'wrap', gap: '0.4rem' },
          children: [
            jsx(Button, {
              type: 'button',
              variant: 'outline',
              onClick: () => setReveal(!reveal),
              children: reveal ? 'Hide' : 'Reveal'
            }),
            jsx(Button, {
              type: 'button',
              variant: 'destructiveOutline',
              disabled: purgeMutation.isPending,
              onClick: () => setPurgeAsk({
                all: false,
                session: selected,
                title: 'Purge this session?',
                description: 'Remove stored placeholders for ' + selected + '.'
              }),
              children: 'Purge'
            })
          ]
        }) : null,
        detail
      ]
    })
  }
  return jsxs('div', {
    style: { display: 'grid', gap: '0.75rem' },
    children: [
      data.persisted === false ? jsx('p', {
        style: {
          margin: 0,
          padding: '0.45rem 0.7rem',
          border: '1px solid var(--ui-stroke-secondary)',
          borderRadius: '6px',
          color: 'var(--ui-text-secondary)',
          background: 'color-mix(in srgb, var(--ui-text-secondary) 8%, transparent)',
          fontSize: '12px'
        },
        children: 'session vault is in memory (persist_vault is off)'
      }) : null,
      main,
      jsxs('div', {
        style: { display: 'flex', gap: '0.4rem' },
        children: [
          jsx(Button, {
            type: 'button',
            variant: 'destructiveOutline',
            disabled: purgeMutation.isPending,
            onClick: () => setPurgeAsk({
              all: true,
              session: null,
              title: 'Purge all sessions?',
              description: 'Remove every stored placeholder from the vault.'
            }),
            children: 'Purge all'
          })
        ]
      }),
      jsx(ConfirmDialog, {
        open: purgeAsk !== null,
        title: purgeAsk ? purgeAsk.title : 'Purge',
        description: purgeAsk ? purgeAsk.description : '',
        confirmLabel: 'Purge',
        destructive: true,
        onClose: () => setPurgeAsk(null),
        onConfirm: async () => {
          if (!purgeAsk) return
          const session = purgeAsk.session
          try {
            await purgeMutation.mutateAsync(session)
          } catch (error) {
            throw new Error(failText(error))
          }
          if (purgeAsk.all || session === selected) {
            setSelected('')
            setReveal(false)
          }
        }
      })
    ]
  })
}

function ToolsTab() {
  const [confirming, setConfirming] = useState(null)
  const [denied, setDenied] = useState('')
  const tools = useQuery({
    queryKey: ['eu-pii', 'tools'],
    queryFn: () => api('/tools'),
    refetchInterval: 5000
  })
  const allow = useMutation({
    mutationFn: (vars) => api('/tools/allow', { method: 'POST', body: vars }),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ['eu-pii', 'tools'] })
  })

  async function change(tool, add, confirm) {
    setDenied('')
    try {
      await allow.mutateAsync({ tool, add, confirm: !!confirm })
    } catch (error) {
      const http = readHttp(error)
      if (http.status === 409 && http.body && http.body.requires_confirm) {
        setConfirming({ tool, reason: denyText(error) })
        return
      }
      if (http.status === 409) {
        setDenied(denyText(error))
        return
      }
      setDenied(failText(error))
    }
  }

  const rows = (tools.data && tools.data.tools) || []
  let body
  if (tools.isLoading) body = jsx(Loading, {})
  else if (tools.isError && !tools.data) body = jsx(Failed, { title: 'Tools unavailable', error: tools.error })
  else if (tools.data && tools.data.error) {
    body = jsx(ErrorState, { title: 'Tools unavailable', description: String(tools.data.error) })
  } else if (!rows.length) {
    body = jsx(EmptyState, {
      title: 'No tools',
      description: 'The advisor has no profile tools to list.'
    })
  } else {
    body = table(
      ['tool', 'source', 'advice', 'reason', 'observed', 'allowlist'],
      rows.map((row) => {
        const name = cell(row.tool)
        const pending = allow.isPending && allow.variables && allow.variables.tool === name
        return jsx('tr', {
          key: name,
          children: [
            jsx('td', { style: CELL, children: name }),
            jsx('td', { style: CELL, children: cell(row.source) }),
            jsx('td', { style: CELL, children: jsx(Badge, { variant: 'outline', style: tone(row.advice), children: cell(row.advice) }) }),
            jsx('td', { style: CELL, children: cell(row.reason) }),
            jsx('td', { style: CELL, children: observedText(row) }),
            jsx('td', {
              style: CELL,
              children: jsx(Switch, {
                checked: row.in_allowlist === true,
                disabled: pending,
                onCheckedChange: (next) => { change(name, !!next, false) },
                'aria-label': 'Allowlist ' + name
              })
            })
          ]
        })
      })
    )
  }
  return jsxs('div', {
    style: { display: 'grid', gap: '0.75rem' },
    children: [
      denied ? jsx('p', { style: { margin: 0, color: 'var(--ui-red)', fontSize: '12px' }, children: denied }) : null,
      body,
      jsx(ConfirmDialog, {
        open: confirming !== null,
        title: 'Allow this tool?',
        description: confirming ? confirming.reason : '',
        confirmLabel: 'Allow',
        onClose: () => setConfirming(null),
        onConfirm: async () => {
          if (!confirming) return
          try {
            await allow.mutateAsync({ tool: confirming.tool, add: true, confirm: true })
          } catch (error) {
            throw new Error(denyText(error))
          }
        }
      })
    ]
  })
}

function kindName(raw) {
  const name = String(raw || '').toLowerCase()
  if (name === 'boolean' || name === 'bool') return 'boolean'
  if (name === 'integer' || name === 'int' || name === 'number') return 'integer'
  if (name === 'list' || name === 'array') return 'list'
  if (name === 'dict' || name === 'object' || name === 'mapping') return 'dict'
  if (name === 'string' || name === 'str') return 'string'
  return ''
}

function kindFromValue(value) {
  if (typeof value === 'boolean') return 'boolean'
  if (typeof value === 'number' && Number.isFinite(value) && Math.floor(value) === value) return 'integer'
  if (Array.isArray(value)) return 'list'
  if (value && typeof value === 'object') return 'dict'
  return 'string'
}

function settingsFields(data) {
  const payload = data && typeof data === 'object' && !Array.isArray(data) ? data : {}
  const current = payload.current && typeof payload.current === 'object' && !Array.isArray(payload.current)
    ? payload.current
    : {}
  const defs = Array.isArray(payload.defs) ? payload.defs : []
  const usable = defs.filter((spec) => spec && typeof spec.key === 'string' && spec.key)
  if (usable.length) {
    return usable.map((spec) => {
      const value = Object.prototype.hasOwnProperty.call(current, spec.key) ? current[spec.key] : spec.default
      return {
        key: spec.key,
        kind: kindName(spec.type) || kindFromValue(value),
        description: typeof spec.description === 'string' ? spec.description : '',
        value: value
      }
    })
  }
  return Object.keys(current).map((key) => ({
    key: key,
    kind: kindFromValue(current[key]),
    description: '',
    value: current[key]
  }))
}

function encodeList(value) {
  if (!Array.isArray(value)) return ''
  const complex = value.some((item) => {
    if (typeof item !== 'string') return true
    return item.indexOf('\n') !== -1 || item.indexOf(',') !== -1
  })
  if (complex) return JSON.stringify(value)
  return value.join('\n')
}

function encodeDict(value) {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return '{}'
  return JSON.stringify(value, null, 2)
}

function encodeDraft(kind, value) {
  if (kind === 'boolean') return value === true
  if (kind === 'integer') return value === undefined || value === null ? '' : String(value)
  if (kind === 'list') return encodeList(value)
  if (kind === 'dict') return encodeDict(value)
  if (value === undefined || value === null) return ''
  return String(value)
}

function decodeDraft(kind, raw) {
  if (kind === 'boolean') return raw === true
  if (kind === 'integer') {
    const text = String(raw).trim()
    if (!/^[-]?[0-9]+$/.test(text)) throw new Error('Enter an integer')
    return Number(text)
  }
  if (kind === 'list') {
    const source = String(raw)
    const trimmed = source.trim()
    if (!trimmed) return []
    if (trimmed.charAt(0) === '[') {
      let parsed
      try {
        parsed = JSON.parse(trimmed)
      } catch (ignored) {
        throw new Error('Enter JSON')
      }
      if (!Array.isArray(parsed)) throw new Error('Enter JSON')
      return parsed
    }
    const items = []
    source.split(/\n|,/).forEach((part) => {
      const item = part.trim()
      if (item) items.push(item)
    })
    return items
  }
  if (kind === 'dict') {
    let parsed
    try {
      parsed = JSON.parse(String(raw))
    } catch (ignored) {
      throw new Error('Enter JSON')
    }
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) throw new Error('Enter JSON')
    return parsed
  }
  return String(raw)
}

function saveProblem(saved) {
  if (!saved || typeof saved !== 'object' || Array.isArray(saved)) return ''
  if (typeof saved.error === 'string' && saved.error) return saved.error
  if (saved.ok === false) return 'Not saved'
  return ''
}

function settingControl(field, raw, onChange, disabled) {
  if (field.kind === 'boolean') {
    return jsx(Switch, {
      checked: raw === true,
      disabled: disabled,
      onCheckedChange: (next) => onChange(!!next),
      'aria-label': field.key
    })
  }
  if (field.kind === 'list' || field.kind === 'dict') {
    return jsx('textarea', {
      value: String(raw),
      disabled: disabled,
      spellCheck: false,
      placeholder: field.kind === 'dict' ? '{}' : 'one per line, or comma-separated',
      onChange: (event) => onChange(event.target.value),
      style: AREA,
      'aria-label': field.key
    })
  }
  return jsx('input', {
    type: field.kind === 'integer' ? 'number' : 'text',
    step: field.kind === 'integer' ? '1' : undefined,
    inputMode: field.kind === 'integer' ? 'numeric' : undefined,
    value: String(raw),
    disabled: disabled,
    onChange: (event) => onChange(event.target.value),
    style: INPUT,
    'aria-label': field.key
  })
}

function SettingsTab() {
  const [drafts, setDrafts] = useState({})
  const [notes, setNotes] = useState({})
  const query = useQuery({
    queryKey: ['eu-pii', 'settings'],
    queryFn: () => api('/settings')
  })
  const save = useMutation({
    mutationFn: (vars) => api('/settings', { method: 'POST', body: { key: vars.key, value: vars.value } })
  })

  function shown(field) {
    if (Object.prototype.hasOwnProperty.call(drafts, field.key)) return drafts[field.key]
    return encodeDraft(field.kind, field.value)
  }

  function edit(key, next) {
    setDrafts((prev) => ({ ...prev, [key]: next }))
    setNotes((prev) => {
      if (!Object.prototype.hasOwnProperty.call(prev, key)) return prev
      const copy = { ...prev }
      delete copy[key]
      return copy
    })
  }

  async function commit(field) {
    let value
    try {
      value = decodeDraft(field.kind, shown(field))
    } catch (error) {
      const text = error && error.message ? error.message : 'Not saved'
      setNotes((prev) => ({ ...prev, [field.key]: { bad: true, text: text } }))
      return
    }
    try {
      const saved = await save.mutateAsync({ key: field.key, value: value })
      const problem = saveProblem(saved)
      if (problem) {
        setNotes((prev) => ({ ...prev, [field.key]: { bad: true, text: problem } }))
        return
      }
      const current = saved && saved.current && typeof saved.current === 'object' && !Array.isArray(saved.current)
        ? saved.current
        : null
      if (current && Object.prototype.hasOwnProperty.call(current, field.key)) {
        const next = encodeDraft(field.kind, current[field.key])
        setDrafts((prev) => ({ ...prev, [field.key]: next }))
      }
      setNotes((prev) => ({ ...prev, [field.key]: { bad: false, text: 'Saved' } }))
      queryClient.invalidateQueries({ queryKey: ['eu-pii', 'settings'] })
      queryClient.invalidateQueries({ queryKey: ['eu-pii', 'status'] })
    } catch (error) {
      setNotes((prev) => ({ ...prev, [field.key]: { bad: true, text: failText(error) } }))
    }
  }

  const data = query.data
  if (query.isLoading) return jsx(Loading, {})
  if (query.isError && !data) return jsx(Failed, { title: 'Settings unavailable', error: query.error })
  if (data && typeof data.error === 'string' && data.error && !data.current && !data.defs) {
    return jsx(ErrorState, { title: 'Settings unavailable', description: data.error })
  }
  const fields = settingsFields(data)
  if (!fields.length) {
    return jsx(EmptyState, {
      title: 'No settings',
      description: 'The backend returned no settings to edit.'
    })
  }
  return jsxs('div', {
    style: { display: 'grid', gap: '0.6rem' },
    children: [
      data && data.config_path ? jsx('p', { style: HINT, children: String(data.config_path) }) : null,
      fields.map((field) => {
        const raw = shown(field)
        const note = notes[field.key]
        const control = settingControl(field, raw, (next) => edit(field.key, next), save.isPending)
        const label = jsx('span', { style: { fontWeight: 600, fontSize: '13px' }, children: field.key })
        return jsxs('section', {
          key: field.key,
          style: CARD,
          children: [
            field.kind === 'boolean' ? jsxs('div', {
              style: { display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '0.75rem' },
              children: [label, control]
            }) : jsxs('div', {
              style: { display: 'grid', gap: '0.35rem' },
              children: [label, control]
            }),
            field.description ? jsx('p', { style: HINT, children: field.description }) : null,
            jsxs('div', {
              style: { display: 'flex', alignItems: 'center', gap: '0.6rem' },
              children: [
                jsx(Button, {
                  type: 'button',
                  variant: 'outline',
                  disabled: save.isPending,
                  onClick: () => { commit(field) },
                  children: 'Save'
                }),
                note ? jsx('span', {
                  style: { fontSize: '12px', color: note.bad ? 'var(--ui-red)' : 'var(--ui-green)' },
                  children: note.text
                }) : null
              ]
            })
          ]
        })
      })
    ]
  })
}

function statusItems(data) {
  return [
    ['Model', data.model_ok ? 'ok' : 'not ready'],
    ['Policy', data.policy_version || 'unknown'],
    ['Fail mode', cell(data.fail_mode) || ''],
    ['Vault', data.persisted_vault ? 'persisted' : 'memory'],
    ['Receipts', cell(data.receipts_path)]
  ]
}

function StatusStrip({ query }) {
  if (query.isLoading) return jsx(Loading, {})
  if (query.isError && !query.data) return jsx(Failed, { title: 'Status unavailable', error: query.error })
  if (!query.data) return jsx(Loading, {})
  return jsx('div', {
    style: { display: 'flex', flexWrap: 'wrap', gap: '0.75rem 1.25rem', fontSize: '12px' },
    children: statusItems(query.data).map((pair) => jsxs('span', {
      key: pair[0],
      style: { minWidth: 0 },
      children: [
        jsx('span', { style: { color: 'var(--ui-text-secondary)' }, children: pair[0] + ' ' }),
        jsx('span', { style: { overflowWrap: 'anywhere' }, children: pair[1] })
      ]
    }))
  })
}

function EuPiiPage({ ctx }) {
  if (ctx && typeof ctx.rest === 'function') bindApi(ctx.rest)
  const [tab, setTab] = useState('receipts')
  const statusQuery = useQuery({
    queryKey: ['eu-pii', 'status'],
    queryFn: () => api('/status'),
    refetchInterval: 5000
  })
  return jsxs('div', {
    style: PAGE,
    children: [
      jsx('h1', { style: { margin: 0, fontSize: '1.4rem', fontWeight: 500 }, children: 'EU PII gate' }),
      jsx(StatusStrip, { query: statusQuery }),
      jsxs(Tabs, {
        value: tab,
        onValueChange: setTab,
        children: [
          jsxs(TabsList, {
            children: [
              jsx(TabsTrigger, { value: 'settings', children: 'Settings' }),
              jsx(TabsTrigger, { value: 'receipts', children: 'Receipts' }),
              jsx(TabsTrigger, { value: 'vault', children: 'Vault' }),
              jsx(TabsTrigger, { value: 'tools', children: 'Tools' })
            ]
          })
        ]
      }),
      tab === 'settings' ? jsx(SettingsTab, {}) : null,
      tab === 'receipts' ? jsx(ReceiptsTab, {}) : null,
      tab === 'vault' ? jsx(VaultTab, {}) : null,
      tab === 'tools' ? jsx(ToolsTab, {}) : null
    ]
  })
}

export default {
  id: 'eu-pii',
  name: 'EU PII',
  register(ctx) {
    bindApi(ctx.rest)
    ctx.register({
      id: 'eu-pii-page',
      area: ROUTES_AREA,
      data: { path: '/eu-pii' },
      render: () => jsx(EuPiiPage, { ctx })
    })
    ctx.register({
      id: 'eu-pii-nav',
      area: SIDEBAR_NAV_AREA,
      data: { path: '/eu-pii', label: 'EU PII', codicon: 'shield' }
    })
  }
}
