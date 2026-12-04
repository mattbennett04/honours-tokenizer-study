import { useCallback, useEffect, useRef, useState } from 'react'
import ReactFlow, {
  Node, Edge, Connection, addEdge,
  useNodesState, useEdgesState,
  MiniMap, Controls, Background, BackgroundVariant,
  ReactFlowInstance,
} from 'reactflow'

import DataNode from './nodes/DataNode'
import UploadedDataNode from './nodes/UploadedDataNode'
import TokenizerNode from './nodes/TokenizerNode'
import ModelNode from './nodes/ModelNode'
import AnimatedEdge from './edges/AnimatedEdge'
import NodePanel from './components/NodePanel'
import SidePanel from './components/SidePanel'
import StatusBar from './components/StatusBar'
import ResultsModal from './components/ResultsModal'
import TokenizerCompare from './components/TokenizerCompare'
import LiveRun from './components/LiveRun'
import { DOMAINS, GRID_TOKENIZERS, TOKENIZER_NAMES } from './utils'
import { TestResults } from './types'
import Icon from './components/Icon'

const nodeTypes = { dataNode: DataNode, uploadedDataNode: UploadedDataNode, tokenizerNode: TokenizerNode, modelNode: ModelNode }
const edgeTypes = { animated: AnimatedEdge }

let nodeIdCounter = 0
/* "ids carry the load time, so a node from an earlier page load never shares its upload folder with a new one" */
const SESSION_TAG = Date.now().toString(36)
const newId = () => `node_${SESSION_TAG}_${++nodeIdCounter}`

/* "wire colour follows the kind of node the wire comes from" */
const EDGE_COLORS: Record<string, string> = {
  dataNode: '#2dd4bf', uploadedDataNode: '#2dd4bf', tokenizerNode: '#a78bfa', modelNode: '#f59e0b',
}

const INITIAL_NODES: Node[] = []
const INITIAL_EDGES: Edge[] = []

export default function App() {
  const [nodes, setNodes, onNodesChange] = useNodesState(INITIAL_NODES)
  const [edges, setEdges, onEdgesChange] = useEdgesState(INITIAL_EDGES)
  const [rfInstance, setRfInstance] = useState<ReactFlowInstance | null>(null)
  const [selectedNode, setSelectedNode] = useState<Node | null>(null)
  const [trainingLog, setTrainingLog] = useState<string[]>([])
  const [logNodeId, setLogNodeId] = useState<string | null>(null)  /* which node the log belongs to */
  const [trainingStatus, setTrainingStatus] = useState('idle')
  const [statusMsg, setStatusMsg] = useState('')
  const wrapperRef = useRef<HTMLDivElement>(null)
  const wsRef = useRef<WebSocket | null>(null)
  /* "id of the job that is running, so it can be cancelled" */
  const jobIdRef = useRef<string | null>(null)
  const trainingNodeRef = useRef<string | null>(null)  /* the node whose job is running */
  const [modal, setModal] = useState<'results' | 'compare' | 'live' | null>(null)
  /* "which report model the Live run window opens with" */
  const [liveModel, setLiveModel] = useState<{ domain?: string; tokenizer?: string; source?: 'main' | 'gui' }>({})
  /* mutable buffer so the 'done' handler always sees all accumulated log lines */
  const logBufferRef = useRef<string[]>([])

  const onConnect = useCallback((params: Connection) => {
    const color = EDGE_COLORS[nodes.find(n => n.id === params.source)?.type ?? ''] ?? '#67e8f9'
    setEdges(eds => addEdge({ ...params, type: 'animated', data: { animated: false, color } }, eds))
  }, [setEdges, nodes])

  const onDragOver = useCallback((e: React.DragEvent) => {
    e.preventDefault()
    e.dataTransfer.dropEffect = 'move'
  }, [])

  const onDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault()
    if (!rfInstance || !wrapperRef.current) return

    const nodeType = e.dataTransfer.getData('nodeType')
    const raw = e.dataTransfer.getData('nodeDefaults')
    if (!nodeType || !raw) return

    const defaults = JSON.parse(raw)
    const bounds = wrapperRef.current.getBoundingClientRect()
    const pos = rfInstance.project({ x: e.clientX - bounds.left, y: e.clientY - bounds.top })

    const node: Node = {
      id: newId(),
      type: nodeType,
      position: pos,
      data: defaults,
    }
    setNodes(ns => [...ns, node])
  }, [rfInstance, setNodes])

  const onNodeClick = useCallback((_: React.MouseEvent, node: Node) => {
    setSelectedNode(node)
  }, [])

  /* "Delete on a selected node closes its side panel, otherwise the panel keeps showing a node that is gone" */
  const onNodesDelete = useCallback((deleted: Node[]) => {
    setSelectedNode(prev => prev && deleted.some(n => n.id === prev.id) ? null : prev)
  }, [])

  const onPaneClick = useCallback(() => {
    setSelectedNode(null)
  }, [])

  const updateNodeData = useCallback((id: string, data: Record<string, unknown>) => {
    setNodes(ns => ns.map(n => n.id === id ? { ...n, data } : n))
    setSelectedNode(prev => prev?.id === id ? { ...prev, data } : prev)
  }, [setNodes])

  /* "merge into whatever the node holds now - settings changed while a job ran must not be reverted when it ends" */
  const patchNodeData = useCallback((id: string, patch: Record<string, unknown>) => {
    setNodes(ns => ns.map(n => n.id === id ? { ...n, data: { ...n.data, ...patch } } : n))
    setSelectedNode(prev => prev?.id === id ? { ...prev, data: { ...prev.data, ...patch } } : prev)
  }, [setNodes])

  /* "only wires that mean something: data feeds a tokeniser or a model, a tokeniser feeds a model,
     and a model takes one data node and one tokeniser" */
  const isValidConnection = useCallback((c: Connection) => {
    const src = nodes.find(n => n.id === c.source)
    const tgt = nodes.find(n => n.id === c.target)
    if (!src || !tgt || src.id === tgt.id) return false
    const isData = src.type === 'dataNode' || src.type === 'uploadedDataNode'
    if (tgt.type === 'tokenizerNode') return isData
    if (tgt.type !== 'modelNode') return false
    if (!isData && src.type !== 'tokenizerNode') return false
    const wired = edges.filter(e => e.target === tgt.id).map(e => nodes.find(n => n.id === e.source)?.type)
    return isData ? !wired.some(t => t === 'dataNode' || t === 'uploadedDataNode') : !wired.includes('tokenizerNode')
  }, [nodes, edges])

  /* set all edges connected to a node to animated or not */
  const setEdgesAnimated = useCallback((nodeId: string, animated: boolean) => {
    setEdges(eds => eds.map(e =>
      (e.source === nodeId || e.target === nodeId)
        ? { ...e, data: { ...e.data, animated } }
        : e
    ))
  }, [setEdges])

  const startTraining = useCallback(async (node: Node) => {
    const d = node.data as Record<string, unknown>
    /* "status before this run, so stopping a retrain leaves a trained node trained instead of untrained" */
    const prevStatus = d.status === 'done' ? 'done' : 'idle'
    /* "the Classifier node used to run train_lm like the GPT node - it now runs train_classifier.py" */
    const action = node.type === 'tokenizerNode' ? 'train_tokenizers'
                 : node.type === 'modelNode'     ? (d.modelType === 'classifier' ? 'train_classifier' : 'train_lm')
                 : null
    if (!action) return

    /* find connected domain/tokenizer from incoming nodes */
    let domain = d.domain as string | undefined
    let tokenizer = d.tokenizer as string | undefined
    let dataAmount = 0
    let dataUnit = 'MB'
    let uploadedNodeId: string | undefined
    let tokenizerDir: string | undefined
    let tokenizerDomain: string | undefined

    /* "a tokenizer node trains only for the domain of the data node wired into it (all five domains if none)" */
    if (node.type === 'tokenizerNode') {
      for (const edge of edges.filter(e => e.target === node.id)) {
        const src = nodes.find(n => n.id === edge.source)
        if (src?.type === 'dataNode') {
          const sd = src.data as Record<string, unknown>
          domain = sd.noisy ? `noisy_${sd.domain}` : (sd.domain as string)
          dataAmount = (sd.dataAmount as number) || 0
          dataUnit = (sd.dataUnit as string) || 'MB'
        }
        /* an uploaded corpus trains the tokeniser too, filed under the node's domain */
        if (src?.type === 'uploadedDataNode') {
          domain = (src.data as Record<string, unknown>).domain as string
          uploadedNodeId = src.id
        }
      }
    }

    /* a model always reads its wires, the stored domain/tokenizer only stand in when nothing is wired */
    if (node.type === 'modelNode') {
      const incoming = edges.filter(e => e.target === node.id)
      for (const edge of incoming) {
        const src = nodes.find(n => n.id === edge.source)
        if (src?.type === 'dataNode') {
          const sd = src.data as Record<string, unknown>
          /* noisy_nl / noisy_code are separate domain names in the training scripts */
          domain = sd.noisy ? `noisy_${sd.domain}` : (sd.domain as string)
          dataAmount = (sd.dataAmount as number) || 0
          dataUnit = (sd.dataUnit as string) || 'MB'
        }
        if (src?.type === 'uploadedDataNode') {
          /* points train_lm.py straight at this node's corpus.txt via --corpus-file,
             bypassing the fixed domain -> filename lookup entirely */
          const sd = src.data as Record<string, unknown>
          domain = sd.domain as string
          uploadedNodeId = src.id
        }
        if (src?.type === 'tokenizerNode') {
          const sd = src.data as Record<string, unknown>
          tokenizer = sd.tokenizerType as string
          if (sd.trainedDomain && sd.trainedDomain !== 'all domains') tokenizerDomain = sd.trainedDomain as string
          /* a report tokeniser lives in trained_tokenizers/, not with the ones trained here */
          if (sd.pretrained) tokenizerDir = 'trained_tokenizers'
        }
      }
    }

    /* a GPT model can't train without a data node and a tokenizer node, so don't send the job */
    if (action === 'train_lm' && (!domain || !tokenizer)) {
      setStatusMsg('Connect a data node and a tokenizer node to the model before training')
      return
    }
    if (action === 'train_lm' && tokenizerDomain && tokenizerDomain !== domain) {
      setStatusMsg(`The tokenizer was trained on ${tokenizerDomain} but the data is ${domain} - train it on ${domain} first`)
      return
    }

    /* closing the old socket makes the back end kill that job, so its node can't stay "running" */
    if (wsRef.current) wsRef.current.close()
    if (jobIdRef.current && trainingNodeRef.current && trainingNodeRef.current !== node.id) {
      setNodes(nds => nds.map(n => n.id === trainingNodeRef.current ? { ...n, data: { ...n.data, status: 'idle' } } : n))
      setEdgesAnimated(trainingNodeRef.current, false)
    }
    trainingNodeRef.current = node.id

    const body: Record<string, unknown> = { action, ...d, dataAmount, dataUnit }
    if (domain) body.domain = domain
    if (tokenizer) body.tokenizer = tokenizer
    if (uploadedNodeId) body.uploadedNodeId = uploadedNodeId
    if (tokenizerDir) body.tokenizerDir = tokenizerDir

    let job_id: string
    try {
      const res = await fetch('/api/jobs', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      })
      if (!res.ok) throw new Error(res.statusText)
      job_id = (await res.json()).job_id
    } catch (err) {
      setTrainingStatus('error')
      setStatusMsg(`Could not reach the back end (${String(err)})`)
      return
    }
    jobIdRef.current = job_id

    logBufferRef.current = []
    setTrainingLog([])
    setLogNodeId(node.id)
    setTrainingStatus('running')
    setStatusMsg(`Training ${node.data.label ?? node.type}${domain ? ` on ${domain}` : ''}…`)
    patchNodeData(node.id, { status: 'running' })
    setEdgesAnimated(node.id, true)

    const ws = new WebSocket(`/ws/${job_id}`)
    wsRef.current = ws

    ws.onmessage = (e) => {
      const msg = JSON.parse(e.data)
      if (msg.type === 'log') {
        logBufferRef.current.push(msg.msg)
        setTrainingLog(prev => [...prev, msg.msg])
      } else if (msg.type === 'started' && msg.cmd) {
        /* "show the exact command in the log, so a run from the GUI can be repeated in a terminal" */
        logBufferRef.current.push(`$ python ${msg.cmd}`)
        setTrainingLog(prev => [...prev, `$ python ${msg.cmd}`])
      } else if (msg.type === 'done') {
        const success = msg.exit_code === 0
        const cancelled = msg.exit_code === -9
        jobIdRef.current = null
        setTrainingStatus(success ? 'done' : cancelled ? 'idle' : 'error')
        setStatusMsg(success ? 'Training complete' : cancelled ? 'Training stopped' : 'Training failed')
        setEdgesAnimated(node.id, false)

        /* use the mutable buffer  - trainingLog state is stale inside this closure */
        const updatedData: Record<string, unknown> = { status: success ? 'done' : cancelled ? prevStatus : 'error' }
        if (action === 'train_tokenizers' && success) updatedData.trainedDomain = domain ?? 'all domains'
        if (action === 'train_lm' && success) {
          /* remember what it was trained on, so the finished model can be opened in the live run */
          updatedData.domain = domain
          updatedData.tokenizer = tokenizer
          const logText = logBufferRef.current.join('\n')
          const pplMatch  = logText.match(/perplexity ≈ ([\d.]+)/)
          const lossMatch = logText.match(/Best val loss\s*:\s*([\d.]+)/)
          if (pplMatch && lossMatch) {
            updatedData.results = {
              bestValLoss: parseFloat(lossMatch[1]),
              perplexity:  parseFloat(pplMatch[1]),
              history: [],
            }
          }
        }
        patchNodeData(node.id, updatedData)
      } else if (msg.type === 'error') {
        jobIdRef.current = null
        setTrainingStatus('error')
        setStatusMsg(`Error: ${msg.msg}`)
        setEdgesAnimated(node.id, false)
        patchNodeData(node.id, { status: 'error' })
      }
    }

    /* "the socket dropping (back end restarted, proxy gone) must not leave the node training forever" */
    ws.onclose = () => {
      if (jobIdRef.current !== job_id) return
      jobIdRef.current = null
      setTrainingStatus('error')
      setStatusMsg('Lost the connection to the back end')
      setEdgesAnimated(node.id, false)
      patchNodeData(node.id, { status: 'error' })
    }
  }, [edges, nodes, patchNodeData, setEdgesAnimated, setNodes])

  const stopTraining = useCallback(async () => {
    if (!jobIdRef.current) return
    await fetch(`/api/jobs/${jobIdRef.current}/cancel`, { method: 'POST' }).catch(() => null)
    setStatusMsg('Stopping…')
  }, [])

  /* "clearing or replacing the canvas also stops a running job - its node is gone, so its Stop button would be too.
     Closing the socket makes the back end kill the job, and onclose ignores it because jobIdRef is cleared first" */
  const dropRunningJob = useCallback(() => {
    if (!jobIdRef.current) return
    jobIdRef.current = null
    trainingNodeRef.current = null
    wsRef.current?.close()
    wsRef.current = null
    setTrainingStatus('idle')
    setStatusMsg('Training stopped')
  }, [])

  /* "source='main' loads the report's 20 models with their test-set results; 'gui' the models trained here" */
  const loadCheckpoints = useCallback(async (source: 'main' | 'gui') => {
    let data: Array<{ domain: string; tokenizer: string; metrics: Record<string, unknown>; test?: TestResults | null }>
    try {
      const res = await fetch(`/api/checkpoints?source=${source}`)
      if (!res.ok) throw new Error(res.statusText)
      data = await res.json()
    } catch (err) {
      setStatusMsg(`Could not reach the back end (${String(err)})`)
      return
    }

    const TOKENIZERS = source === 'main' ? GRID_TOKENIZERS : ['bpe', ...GRID_TOKENIZERS]

    /* "spacing for the restyled node cards, which are taller and wider than before" */
    const COL_W   = 215
    const ROW_H   = 190
    const START_X = 300  // leave room for data nodes at x=60
    const START_Y = 60

    const newNodes: Node[] = []
    const newEdges: Edge[] = []
    let placed = 0  /* "the ablation checkpoints are not in the grid, so count only the models put on the canvas" */

    /* one data node per domain on the left */
    const domainNodeId: Record<string, string> = {}
    DOMAINS.forEach((domain, row) => {
      const id = newId()
      domainNodeId[domain] = id
      const domainBase = domain.replace('noisy_', '')
      newNodes.push({
        id,
        type: 'dataNode',
        position: { x: 60, y: START_Y + row * ROW_H },
        data: {
          label: domain.replace('_', ' '),
          domain: domainBase as 'nl' | 'code' | 'mixed',
          noisy: domain.startsWith('noisy_'),
          noiseLevel: domain.startsWith('noisy_') ? 'medium' : 'clean',
          split: 'train',
        },
      })
    })

    /* one model node per checkpoint in a 5×5 grid */
    data.forEach(({ domain, tokenizer, metrics, test }) => {
      const row = DOMAINS.indexOf(domain)
      const col = TOKENIZERS.indexOf(tokenizer)
      if (row < 0 || col < 0) return

      const history = (metrics.history as Array<{ epoch: number; train_loss: number; val_loss: number }>) ?? []
      const bestValLoss = (metrics.best_val_loss as number) ?? 0
      const perplexity  = (metrics.best_val_ppl  as number) ?? 0
      /* "read the real architecture from the checkpoint's config - these used to be hard-coded
         (and epochs was filled with n_layer)" */
      const cfg = (metrics.config as Record<string, number> | undefined) ?? {}

      const id = newId()
      placed++
      newNodes.push({
        id,
        type: 'modelNode',
        position: { x: START_X + col * COL_W, y: START_Y + row * ROW_H },
        data: {
          label: TOKENIZER_NAMES[tokenizer] ?? tokenizer.replace(/_/g, ' '),
          modelType: 'gpt',
          status: 'done',
          /* the report's models are read-only, like the ones dragged from the panel */
          pretrained: source === 'main',
          domain,
          tokenizer,
          epochs: history.length || 5,
          batchSize: source === 'main' ? 128 : 32,
          contextLen: cfg.context_len ?? 256,
          nLayer: cfg.n_layer ?? 4, nHead: cfg.n_head ?? 4, nEmbd: cfg.n_embd ?? 128, lr: 3e-4,
          nParams: metrics.n_params as number | undefined,
          results: { bestValLoss, perplexity, history, test: test ?? undefined },
        },
      })

      /* wire data node → model node */
      newEdges.push({
        id: `e_${domainNodeId[domain]}_${id}`,
        source: domainNodeId[domain],
        target: id,
        type: 'animated',
        data: { animated: false, color: EDGE_COLORS.dataNode },
      })
    })

    dropRunningJob()
    setNodes(newNodes)
    setEdges(newEdges)
    setSelectedNode(null)
    setStatusMsg(`Loaded ${placed} ${source === 'main' ? 'report' : 'GUI'} model${placed === 1 ? '' : 's'}`)
    setTrainingStatus('done')

    /* fit view after React re-renders */
    setTimeout(() => rfInstance?.fitView({ padding: 0.1 }), 100)
  }, [rfInstance, setNodes, setEdges, dropRunningJob])

  /* "opening the GUI with ?load=report puts the report's 20 models on the canvas straight away - a
     one-click start for a demo" */
  const autoLoaded = useRef(false)
  useEffect(() => {
    if (!rfInstance || autoLoaded.current) return
    autoLoaded.current = true
    const params = new URLSearchParams(window.location.search)
    /* "?view=results or ?view=compare opens that window straight away" */
    const view = params.get('view')
    if (view === 'results' || view === 'compare' || view === 'live') setModal(view)
    const load = params.get('load')
    if (load === 'report' || load === 'gui') {
      loadCheckpoints(load === 'report' ? 'main' : 'gui')
    }
  }, [rfInstance, loadCheckpoints])

  return (
    <div style={{ display: 'flex', flexDirection: 'column', height: '100vh' }}>
      {/* toolbar */}
      <div className="toolbar">
        <div className="toolbar-logo">
          <div className="toolbar-logo-mark"><Icon name="layers" size={17} /></div>
          <div>
            <div className="toolbar-title">Tokenizer Lab</div>
            <div className="toolbar-subtitle">4 tokenizers · 5 domains · 20 language models</div>
          </div>
        </div>
        <div className="toolbar-divider" />
        <button className="btn btn-ghost" onClick={() => setModal('results')} title="Test-set results of the report's 20 models">
          <Icon name="chart" size={14} /> Results
        </button>
        <button className="btn btn-ghost" onClick={() => setModal('compare')} title="See how each tokenizer splits your own text">
          <Icon name="compare" size={14} /> Compare Tokenizers
        </button>
        <button className="btn btn-ghost btn-live" onClick={() => { setLiveModel({}); setModal('live') }}
          title="Type text and watch it go through a tokeniser and a language model">
          <Icon name="play" size={13} /> Live Run
        </button>
        <div className="toolbar-spacer" />
        <button className="btn btn-ghost" onClick={() => { dropRunningJob(); setNodes([]); setEdges([]); setSelectedNode(null) }} title="Clear canvas">
          <Icon name="trash" size={14} /> Clear
        </button>
        <button className="btn btn-ghost" onClick={() => loadCheckpoints('gui')} title="Models trained from this GUI">
          <Icon name="download" size={14} /> GUI Models
        </button>
        <button className="btn btn-cyan" onClick={() => loadCheckpoints('main')} title="The 20 models from the report, with test results">
          <Icon name="spark" size={14} /> Load Report Models
        </button>
      </div>

      {/* main area */}
      <div style={{ flex: 1, position: 'relative' }}>
        <NodePanel />

        <div
          ref={wrapperRef}
          className="canvas-wrap"
          style={{ position: 'absolute', left: 220, right: selectedNode ? 300 : 0, top: 0, bottom: 0 }}
          onDragOver={onDragOver}
          onDrop={onDrop}
        >
          {/* "faint column bands for the three stages of the pipeline, shown only on the empty canvas - they
              are fixed to the screen, so once nodes are placed and the canvas moves they would line up
              with the wrong nodes" */}
          {nodes.length === 0 && <div className="stage-bands">
            {[['1', 'Data', '#2dd4bf'], ['2', 'Tokenisers', '#a78bfa'], ['3', 'Models', '#f59e0b']].map(([n, label, c]) => (
              <div key={n} className="stage-band">
                <div className="stage-band-label"><span className="num" style={{ background: c }}>{n}</span>{label}</div>
              </div>
            ))}
          </div>}

          {nodes.length === 0 && (
            <div className="empty-state">
              <div className="empty-state-mark"><Icon name="layers" size={22} /></div>
              <h2>Build a tokenizer pipeline</h2>
              <p>
                Drag data, tokenisers and models from the left panel and wire them together, or load the
                20 language models from the report to explore their results.
              </p>
              <div className="empty-state-actions">
                <button className="btn btn-cyan" onClick={() => loadCheckpoints('main')}>
                  <Icon name="spark" size={14} /> Load Report Models
                </button>
                <button className="btn btn-ghost" onClick={() => setModal('compare')}>
                  <Icon name="compare" size={14} /> Compare Tokenizers
                </button>
              </div>
            </div>
          )}
          <ReactFlow
            nodes={nodes}
            edges={edges}
            nodeTypes={nodeTypes}
            edgeTypes={edgeTypes}
            onNodesChange={onNodesChange}
            onEdgesChange={onEdgesChange}
            onConnect={onConnect}
            isValidConnection={isValidConnection}
            onNodesDelete={onNodesDelete}
            onNodeClick={onNodeClick}
            onPaneClick={onPaneClick}
            onInit={setRfInstance}
            fitView
            deleteKeyCode="Delete"
          >
            <Background variant={BackgroundVariant.Dots} color="#1f3350" gap={22} size={1.4} />
            <MiniMap nodeColor={n => EDGE_COLORS[n.type ?? ''] ?? '#374151'} nodeBorderRadius={6}
              maskColor="rgba(3,6,12,0.7)" pannable zoomable />
            <Controls />
          </ReactFlow>
        </div>

        <SidePanel
          node={selectedNode}
          onClose={() => setSelectedNode(null)}
          onUpdateData={updateNodeData}
          onTrain={startTraining}
          onStop={stopTraining}
          onLiveRun={(domain, tokenizer, source) => { setLiveModel({ domain, tokenizer, source }); setModal('live') }}
          incoming={selectedNode
            ? edges.filter(e => e.target === selectedNode.id)
                .map(e => nodes.find(n => n.id === e.source))
                .filter((n): n is Node => !!n)
            : []}
          trainingLog={logNodeId === selectedNode?.id ? trainingLog : []}
          trainingStatus={trainingStatus}
        />
      </div>

      {modal === 'results' && <ResultsModal onClose={() => setModal(null)} />}
      {modal === 'compare' && <TokenizerCompare onClose={() => setModal(null)} />}
      {modal === 'live' && <LiveRun onClose={() => setModal(null)} initialDomain={liveModel.domain} initialTokenizer={liveModel.tokenizer} initialSource={liveModel.source} />}

      <StatusBar
        status={trainingStatus}
        message={statusMsg}
        nodeCount={nodes.length}
        edgeCount={edges.length}
      />
    </div>
  )
}
