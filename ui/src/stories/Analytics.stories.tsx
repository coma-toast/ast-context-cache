import type { Meta, StoryObj } from '@storybook/react-vite'
import { StoryFrame } from '../storybook/StoryFrame'
import { AnalyticsView } from '../tabs/AnalyticsTab'
import type { AnalyticsData } from '../api/types'
import type { IndexChartsData } from '../components/analytics/IndexCharts'
import { fixtureAnalytics, fixtureAnalyticsEmpty, fixtureAnalyticsSparse, fixtureIndexCharts, fixtureIndexChartsEmpty, fixtureSlowCalls } from '../storybook/analyticsFixtures'

const meta: Meta = {
  title: 'Dashboard/Analytics',
}

export default meta

type Story = StoryObj

const page = (data: AnalyticsData | null, index: IndexChartsData, error = '') => (
  <StoryFrame>
    <AnalyticsView data={data} index={index} range="30d" loading={false} error={error} onRangeChange={() => {}} onRefresh={() => {}} loadSlowest={async () => fixtureSlowCalls} />
  </StoryFrame>
)

/** A busy month with idle days, three slow tools, and timeouts late in the range. */
export const WithData: Story = { render: () => page(fixtureAnalytics, fixtureIndexCharts) }

/** Three days of calls in thirty: the axis stays even and the latency lines are single points. */
export const Sparse: Story = { render: () => page(fixtureAnalyticsSparse, fixtureIndexCharts) }

/** No calls yet and nothing indexed. */
export const Empty: Story = { render: () => page(fixtureAnalyticsEmpty, fixtureIndexChartsEmpty) }

/** The first load failed. */
export const LoadFailed: Story = { render: () => page(null, fixtureIndexChartsEmpty, '/api/dashboard/analytics: HTTP 500') }
