import type { Meta, StoryObj } from '@storybook/react-vite'
import { StoryFrame } from '../storybook/StoryFrame'
import { SettingsTab } from '../tabs/SettingsTab'
import { EmbedQueueSettingsSection } from '../components/EmbedQueueSettingsSection'
import { FeaturesSection } from '../components/FeaturesSection'
import { HandoffSettingsSection } from '../components/HandoffSettingsSection'
import { EmbeddingSection, SecondEmbedderSection } from '../components/SettingsFormSections'
import { ProjectsSection } from '../components/ProjectsSection'
import { NetworkAccessSection } from '../components/NetworkAccessSection'
import { IndexRemovalsSection } from '../components/RemovalsSection'
import { DormantProjectsSection } from '../components/RetentionSection'
import { DormancySweepSection } from '../components/SweepSection'
import { fixtureIndexHealth, fixtureMcpTier, fixtureSettings } from '../storybook/fixtures'

const meta: Meta = {
  title: 'Dashboard/Settings',
}

export default meta

type Story = StoryObj

export const EmbeddingAndVirtual: Story = {
  render: () => (
    <StoryFrame>
      <SettingsTab data={fixtureSettings} mcpTier={fixtureMcpTier} onRefresh={() => {}} />
    </StoryFrame>
  ),
}

/** Features card alone: defaults, a dashboard setting, an env-locked flag, and nested handoff children. */
export const Features: Story = {
  render: () => (
    <StoryFrame>
      <FeaturesSection />
    </StoryFrame>
  ),
}

/** Handoff limits card: every knob at its default, with max depth locked by its env var. */
export const Handoff: Story = {
  render: () => (
    <StoryFrame>
      <HandoffSettingsSection data={fixtureSettings} />
    </StoryFrame>
  ),
}

/** Network access card: extra addresses (one failing to bind), env-locked trusted hosts, no token yet. */
export const NetworkAccess: Story = {
  render: () => (
    <StoryFrame>
      <NetworkAccessSection />
    </StoryFrame>
  ),
}

/** Embed queue limits card: live depth beside each limit, background locked by EMBED_QUEUE_LOW_CAP. */
export const EmbedQueue: Story = {
  render: () => (
    <StoryFrame>
      <EmbedQueueSettingsSection data={fixtureSettings} indexHealth={fixtureIndexHealth} />
    </StoryFrame>
  ),
}

/** Index removals card: a delete reclaiming disk space, a dormancy sweep on project 2 of 3, and the recent list. */
export const IndexRemovals: Story = {
  render: () => (
    <StoryFrame>
      <IndexRemovalsSection />
    </StoryFrame>
  ),
}

/**
 * Dormancy sweep card: Projects and Spaces ticked, dormancy on, a sweep going dormant on project 2 of 3,
 * and the last real sweep grouped by space. "Preview sweep" swaps in a preview; "Run sweep now" asks first.
 */
export const DormancySweep: Story = {
  render: () => (
    <StoryFrame>
      <DormancySweepSection />
    </StoryFrame>
  ),
}

/** Dormant projects card: report-only, pinned default locked by its environment variable. */
export const DormantProjects: Story = {
  render: () => (
    <StoryFrame>
      <DormantProjectsSection />
    </StoryFrame>
  ),
}

const embeddingStory = (backend: string, extra: Partial<typeof fixtureSettings> = {}): Story => ({
  render: () => (
    <StoryFrame>
      <EmbeddingSection data={{ ...fixtureSettings, EmbedBackend: backend, EmbedActiveBackend: backend, ...extra }} />
    </StoryFrame>
  ),
})

/** Embedding card, local model: the device (Neural Engine / GPU / CPU), model folder and runtime library. */
export const EmbeddingOnnx: Story = embeddingStory('onnx', { EmbedOnnxProvider: 'coreml-ane' })

/** Embedding card, plain HTTP endpoint: URL, a saved bearer that is never shown, and the request timeout. */
export const EmbeddingHttp: Story = embeddingStory('http', { EmbedHTTPURL: 'http://127.0.0.1:8080/embed', EmbedHTTPBearerSet: true })

/** Embedding card, Ollama: host and model, with the host overridden by its environment variable. */
export const EmbeddingOllama: Story = embeddingStory('ollama', { EmbedEnvOverrides: ['OLLAMA_HOST'] })

/** Embedding card, OpenAI-compatible API: base URL, saved key, model, dimensions and timeout. */
export const EmbeddingOpenAI: Story = embeddingStory('openai', {
  EmbedOpenAIBaseURL: 'https://llm.example.com/v1',
  EmbedOpenAIAPIKeySet: true,
  EmbedOpenAIModel: 'text-embedding-3-small',
  EmbedOpenAIDimensions: '768',
  EmbedRemoteTimeout: '90s',
})

/** Embedding card, Docker Model Runner: URL, model and dimensions. */
export const EmbeddingDocker: Story = embeddingStory('docker', {
  EmbedDockerURL: 'http://127.0.0.1:12434',
  EmbedDockerModel: 'ai/qwen3-embedding',
  EmbedDockerDimensions: '768',
})

/** Projects card: sortable table, pinned first and the empty "/" project last; click a row for its detail panel. */
export const Projects: Story = {
  render: () => (
    <StoryFrame>
      <ProjectsSection data={fixtureSettings} onRefresh={() => {}} />
    </StoryFrame>
  ),
}

const embedders = (extra: Partial<typeof fixtureSettings>): Story => ({
  render: () => (
    <StoryFrame>
      <EmbeddingSection data={{ ...fixtureSettings, ...extra }} />
      <SecondEmbedderSection data={{ ...fixtureSettings, ...extra }} />
    </StoryFrame>
  ),
})

/** A small host: one embedder, and the option to add a second. */
export const OneEmbedder: Story = embedders({ EmbedAuxWorkers: 0 })

/** A larger machine: a remote embedder 1 plus a local embedder 2 on the Neural Engine with its own workers. */
export const TwoEmbedders: Story = embedders({
  EmbedBackend: 'openai',
  EmbedActiveBackend: 'openai',
  EmbedActiveModel: 'text-embedding-3-small',
  EmbedOpenAIBaseURL: 'https://llm.example.com/v1',
  EmbedOpenAIAPIKeySet: true,
  EmbedOpenAIModel: 'text-embedding-3-small',
  EmbedAuxBackend: 'onnx',
  EmbedAuxOnnxProvider: 'coreml-ane',
  EmbedAuxWorkers: 4,
})
