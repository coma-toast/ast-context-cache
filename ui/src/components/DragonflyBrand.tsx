import { Box, Chip, Stack, Typography } from '@mui/material'

const BRAND_SERIF = '"Lora", "Baskerville", "Iowan Old Style", "Palatino Linotype", Georgia, serif'

/** Clean Inn Plaque SVG mark inspired by the Gilmore Girls Dragonfly Inn. */
export function DragonflyLogo({ size = 32 }: { size?: number }) {
  return (
    <Box
      component="svg"
      xmlns="http://www.w3.org/2000/svg"
      width={size}
      height={size}
      viewBox="0 0 48 48"
      role="img"
      aria-label="Dragonfly logo"
      sx={{ display: 'block', flexShrink: 0 }}
    >
      <rect x="2.5" y="2.5" width="43" height="43" rx="11" fill="#142c26" stroke="#ddb968" strokeWidth="2" />
      <path d="M22.2 18.2C16.2 14 9 14.2 8.6 17.4 8.2 20.6 15.2 22 22.2 20Z" fill="#4cb8a8" />
      <path d="M25.8 18.2C31.8 14 39 14.2 39.4 17.4 39.8 20.6 32.8 22 25.8 20Z" fill="#4cb8a8" />
      <path d="M22.4 20.8C16.6 21.4 10.6 23.4 11 26.2 11.5 29 17.4 27.6 22.6 22.6Z" fill="#2e847c" />
      <path d="M25.6 20.8C31.4 21.4 37.4 23.4 37 26.2 36.5 29 30.6 27.6 25.4 22.6Z" fill="#2e847c" />
      <circle cx="24" cy="14" r="1.9" fill="#f0d898" />
      <path d="M22.7 17.2C22.7 16.4 25.3 16.4 25.3 17.2L24.5 36.6C24.3 37.8 23.7 37.8 23.5 36.6Z" fill="#f0d898" />
    </Box>
  )
}

/** Sidebar brand lockup pairing the Clean Inn Plaque emblem with serif Dragonfly typography. */
export function DragonflySidebarHeader({ instanceName }: { instanceName?: string }) {
  const trimmed = instanceName?.trim() || ''
  return (
    <Box sx={{ mb: 2 }}>
      <Stack direction="row" spacing={1.25} sx={{ alignItems: 'center' }}>
        <DragonflyLogo size={34} />
        <Box sx={{ minWidth: 0 }}>
          <Typography
            variant="h6"
            sx={{
              fontFamily: BRAND_SERIF,
              fontWeight: 700,
              lineHeight: 1.15,
              color: '#f4e6c2',
              letterSpacing: '0.01em',
            }}
          >
            Dragonfly
          </Typography>
          <Stack direction="row" spacing={0.75} sx={{ alignItems: 'center', mt: 0.25, flexWrap: 'wrap' }} useFlexGap>
            {trimmed && (
              <Chip
                size="small"
                label={trimmed}
                sx={{
                  height: 18,
                  fontSize: 10.5,
                  fontWeight: 600,
                  color: 'primary.main',
                  bgcolor: 'rgba(88, 166, 255, 0.12)',
                  border: '1px solid rgba(88, 166, 255, 0.3)',
                  '& .MuiChip-label': { px: 0.75 },
                }}
              />
            )}
            <Typography variant="caption" color="text.secondary" sx={{ lineHeight: 1.2 }}>
              Operator dashboard
            </Typography>
          </Stack>
        </Box>
      </Stack>
      <Box
        sx={{
          mt: 1.5,
          height: '1px',
          background: 'linear-gradient(90deg, rgba(221, 185, 104, 0.45), rgba(221, 185, 104, 0.05))',
        }}
      />
    </Box>
  )
}
