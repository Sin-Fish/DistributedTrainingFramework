import { createStore } from 'vuex'
import api from '../services/api'

export default createStore({
  state: {
    serverStatus: {
      id: 'server',
      name: '服务器',
      status: 'idle',
      loss: 0,
      accuracy: 0,
      epoch: 0,
      trainingRound: 0,
      clients: 0,
      trainingQueueSize: 0
    },
    clients: [],
    refreshInterval: null,
    isLoading: false,
    error: null
  },
  mutations: {
    SET_SERVER_STATUS(state, status) {
      state.serverStatus = { ...state.serverStatus, ...status }
    },
    SET_CLIENTS(state, clients) {
      state.clients = clients
    },
    UPDATE_CLIENT(state, { clientId, data }) {
      const index = state.clients.findIndex(c => c.id === clientId)
      if (index !== -1) {
        state.clients[index] = { ...state.clients[index], ...data }
      }
    },
    SET_LOADING(state, loading) {
      state.isLoading = loading
    },
    SET_ERROR(state, error) {
      state.error = error
    },
    SET_REFRESH_INTERVAL(state, interval) {
      state.refreshInterval = interval
    }
  },
  actions: {
    // 获取服务器状态
    async fetchServerStatus({ commit }) {
      try {
        const status = await api.getServerStatus()
        commit('SET_SERVER_STATUS', status)
      } catch (error) {
        commit('SET_ERROR', error.message)
        console.error('获取服务器状态失败:', error)
      }
    },

    // 获取客户端列表
    async fetchClients({ commit }) {
      try {
        commit('SET_LOADING', true)
        const clients = await api.getClients()
        commit('SET_CLIENTS', clients)
        commit('SET_LOADING', false)
      } catch (error) {
        commit('SET_ERROR', error.message)
        commit('SET_LOADING', false)
        console.error('获取客户端列表失败:', error)
      }
    },

    // 刷新所有数据
    async refreshAll({ dispatch }) {
      await Promise.all([
        dispatch('fetchServerStatus'),
        dispatch('fetchClients')
      ])
    },

    // 启动训练
    async startTraining({ dispatch }) {
      try {
        const result = await api.startTraining()
        // 训练启动后刷新数据
        setTimeout(() => {
          dispatch('refreshAll')
        }, 1000)
        return { success: true, data: result }
      } catch (error) {
        console.error('启动训练失败:', error)
        const errorMessage = error.response?.data?.detail || error.response?.data?.message || error.message
        return { success: false, error: errorMessage }
      }
    },

    // 触发模型聚合
    async aggregateModels({ dispatch }) {
      try {
        await api.aggregateModels()
        // 聚合后刷新数据
        setTimeout(() => {
          dispatch('refreshAll')
        }, 1000)
        return { success: true }
      } catch (error) {
        console.error('模型聚合失败:', error)
        return { success: false, error: error.message }
      }
    },

    // 开始自动刷新
    startAutoRefresh({ commit, dispatch }, interval = 3000) {
      // 先立即刷新一次
      dispatch('refreshAll')
      
      // 设置定时刷新
      const refreshInterval = setInterval(() => {
        dispatch('refreshAll')
      }, interval)
      
      commit('SET_REFRESH_INTERVAL', refreshInterval)
    },

    // 停止自动刷新
    stopAutoRefresh({ commit, state }) {
      if (state.refreshInterval) {
        clearInterval(state.refreshInterval)
        commit('SET_REFRESH_INTERVAL', null)
      }
    }
  },
  modules: {
  }
})