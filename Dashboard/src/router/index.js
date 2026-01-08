import { createRouter, createWebHistory } from 'vue-router'
import Dashboard from '../views/Dashboard.vue'
import ControlPanel from '../components/ControlPanel.vue'

const routes = [
  {
    path: '/',
    name: 'Dashboard',
    component: Dashboard
  },
  {
    path: '/control',
    name: 'ControlPanel',
    component: ControlPanel
  }
]

const router = createRouter({
  history: createWebHistory(),
  routes
})

export default router