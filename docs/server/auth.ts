import { admin } from 'better-auth/plugins'
import { defineAuth } from 'vite-hub/auth'
import { authDatabase } from 'vite-hub/auth/database'

// Nobody signs up on gpu-engine.dev: there is no sign-in method. Site access in the Console signs its members in, which
// shows them the Console link in the tools pill, and admin() keeps that grant as a role. Auth signs with the Worker's
// VITEHUB_SECRET secret.
export default defineAuth({
  appName: 'gpu-engine',
  database: authDatabase(),
  plugins: [admin()],
})
