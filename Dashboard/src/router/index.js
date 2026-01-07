import { createRouter, createWebHistory } from 'vue-router'
import ClientList from '../components/ClientList.vue'
import ClientDetail from '../components/ClientDetail.vue'

const routes = [
  {
    path: '/',
    name: 'ClientList',
    component: ClientList
  },
  {
    path: '/client/:id',
    name: 'ClientDetail',
    component: ClientDetail,
    props: true
  }
]

const router = createRouter({
  history: createWebHistory(),
  routes
})

export default router