import type { Meta, StoryObj } from '@storybook/react-vite'
import { Box } from '@mui/material'
import { StoryFrame } from '../storybook/StoryFrame'
import { DragonflyEngineCard } from '../components/DragonflyEngineCard'
import { HealthBar } from '../components/HealthBar'
import { IndexHealthSection } from '../tabs/IndexHealthSection'
import { OverviewTab } from '../tabs/OverviewTab'
import { CorpusChart } from '../components/CorpusChart'
import { WatchersPanel } from '../components/WatchersPanel'
import { fixtureContextSessions, fixtureFeatureCoverage, fixtureHandoffTrees, fixtureHealth, fixtureHostUsage, fixtureIndexHealth, fixtureStats, fixtureWeeklyDigest } from '../storybook/fixtures'

const meta: Meta = {
  title: 'Dashboard/Overview',
}

export default meta

type Story = StoryObj

export const Hero: Story = {
  render: () => (
    <StoryFrame>
      <Box sx={{ mb: 2 }}>
        <HealthBar health={fixtureHealth} />
      </Box>
      <IndexHealthSection data={fixtureIndexHealth} onRefresh={() => {}} />
      <OverviewTab stats={fixtureStats} weeklyDigest={fixtureWeeklyDigest} contextSessions={fixtureContextSessions} />
      <WatchersPanel watchers={fixtureIndexHealth.Watchers || []} onRefresh={() => {}} />
      <Box sx={{ mt: 2 }}>
        <CorpusChart data={fixtureIndexHealth} />
      </Box>
    </StoryFrame>
  ),
}

/** Token savings first: activity, the 7-day digest, virtual context, and handoff trees (the README hero). */
export const Savings: Story = {
  render: () => (
    <StoryFrame>
      <Box sx={{ mb: 2 }}>
        <HealthBar health={fixtureHealth} />
      </Box>
      <OverviewTab
        stats={fixtureStats}
        weeklyDigest={fixtureWeeklyDigest}
        featureCoverage={fixtureFeatureCoverage}
        contextSessions={fixtureContextSessions}
        handoffTrees={fixtureHandoffTrees}
        hostUsage={fixtureHostUsage}
      />
    </StoryFrame>
  ),
}

export const IndexRuntime: Story = {
  render: () => (
    <StoryFrame>
      <Box sx={{ mb: 2 }}>
        <HealthBar health={fixtureHealth} />
      </Box>
      <IndexHealthSection data={fixtureIndexHealth} onRefresh={() => {}} />
    </StoryFrame>
  ),
}

export const EngineStandalone: Story = {
  render: () => (
    <StoryFrame minHeight={0}>
      <Box sx={{ mb: 2 }}>
        <HealthBar health={fixtureHealth} />
      </Box>
      <DragonflyEngineCard initialStats={{ enabled: false, connected: false }} />
    </StoryFrame>
  ),
}

export const EngineConnected: Story = {
  render: () => (
    <StoryFrame minHeight={0}>
      <Box sx={{ mb: 2 }}>
        <HealthBar health={fixtureHealth} />
      </Box>
      <DragonflyEngineCard
        initialStats={{
          enabled: true,
          connected: true,
          mode: 'dynamic',
          totals: {
            total_entries: 59111,
            saved_decode_steps: 11898,
            verify_hit_rate: 0.581,
            token_accept_rate: 0.282,
            avg_accepted_length: 3.79,
          },
          repos: [
            {
              repo_id: 'ds-idx-3-task-isolated',
              by_order: {
                '3': { entries: 2026, accept_rate: 0.265, avg_accepted_length: 2.15 },
                '4': { entries: 1123, accept_rate: 0.324, avg_accepted_length: 3.27 },
                '5': { entries: 680, accept_rate: 0.377, avg_accepted_length: 4.14 },
                '6': { entries: 3975, accept_rate: 0.249, avg_accepted_length: 5.46 },
                '7': { entries: 13386, accept_rate: 0.246, avg_accepted_length: 5.26 },
                '8': { entries: 28151, accept_rate: 0.267, avg_accepted_length: 5.73 },
              },
            },
          ],
        }}
      />
    </StoryFrame>
  ),
}
