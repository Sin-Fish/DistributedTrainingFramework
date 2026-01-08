/**
 * API服务
 * 封装所有与后端API的交互
 */
import axios from 'axios'

// 创建axios实例
const api = axios.create({
  baseURL: process.env.VUE_APP_API_BASE_URL || 'http://localhost:8000',
  timeout: 30000,
  headers: {
    'Content-Type': 'application/json'
  }
})

// 请求拦截器
api.interceptors.request.use(
  config => {
    return config
  },
  error => {
    return Promise.reject(error)
  }
)

// 响应拦截器
api.interceptors.response.use(
  response => {
    return response.data
  },
  error => {
    console.error('API请求错误:', error)
    return Promise.reject(error)
  }
)

export default {
  // 获取服务器状态
  async getServerStatus() {
    try {
      // 先尝试获取详细状态
      let data
      try {
        data = await api.get('/api/system/status')
      } catch (e) {
        // 如果详细状态接口不存在，使用基础接口
        data = await api.get('/')
      }
      
      return {
        id: 'server',
        name: '服务器',
        status: data.status === '运行中' || data.status === 'running' ? 'running' : 'idle',
        loss: data.aggregated_loss || 0,
        accuracy: data.aggregated_accuracy || 0,
        epoch: 0, // 服务器不跟踪epoch
        trainingRound: data.current_round || 0,
        clients: data.client_count || 0,
        trainingQueueSize: data.training_queue_size || 0
      }
    } catch (error) {
      console.error('获取服务器状态失败:', error)
      throw error
    }
  },

  // 获取所有客户端
  async getClients() {
    try {
      const data = await api.get('/api/system/clients')
      // 将对象转换为数组
      const clients = Object.keys(data).map(clientId => {
        const clientInfo = data[clientId]
        return {
          id: clientId,
          name: `客户端 ${clientId.split('_').pop() || clientId}`,
          status: clientInfo.status || 'idle',
          loss: clientInfo.loss || 0,
          accuracy: clientInfo.accuracy || 0,
          epoch: clientInfo.epoch || 0,
          trainingRound: clientInfo.training_round || 0,
          dataAmount: clientInfo.sample_count || 0,
          lastSeen: clientInfo.last_seen || '',
          progress: clientInfo.progress || 0,
          registeredAt: clientInfo.registered_at || ''
        }
      })
      return clients
    } catch (error) {
      console.error('获取客户端列表失败:', error)
      throw error
    }
  },

  // 启动训练
  async startTraining() {
    try {
      const data = await api.get('/api/training/start')
      return data
    } catch (error) {
      console.error('启动训练失败:', error)
      throw error
    }
  },

  // 触发模型聚合
  async aggregateModels() {
    try {
      const data = await api.post('/api/training/aggregate')
      return data
    } catch (error) {
      console.error('模型聚合失败:', error)
      throw error
    }
  },

  // 更新客户端状态
  async updateClientStatus(clientId, status, progress = null) {
    try {
      const data = await api.post('/api/client/status', {
        client_id: clientId,
        status: status,
        progress: progress
      })
      return data
    } catch (error) {
      console.error('更新客户端状态失败:', error)
      throw error
    }
  },

  // ==================== 进程管理API ====================
  
  // 启动服务器进程
  async startServerProcess(host = '0.0.0.0', port = 8000, configPath = null) {
    try {
      const params = { host, port }
      if (configPath) params.config_path = configPath
      const data = await api.post('/api/process/server/start', null, { params })
      return data
    } catch (error) {
      console.error('启动服务器进程失败:', error)
      throw error
    }
  },

  // 停止服务器进程
  async stopServerProcess() {
    try {
      const data = await api.post('/api/process/server/stop')
      return data
    } catch (error) {
      console.error('停止服务器进程失败:', error)
      throw error
    }
  },

  // 启动客户端进程
  async startClientProcess(clientId, serverUrl, dataPath = null, configPath = null) {
    try {
      const params = { client_id: clientId, server_url: serverUrl }
      if (dataPath) params.data_path = dataPath
      if (configPath) params.config_path = configPath
      const data = await api.post('/api/process/client/start', null, { params })
      return data
    } catch (error) {
      console.error('启动客户端进程失败:', error)
      throw error
    }
  },

  // 停止客户端进程
  async stopClientProcess(clientId) {
    try {
      const data = await api.post('/api/process/client/stop', null, { params: { client_id: clientId } })
      return data
    } catch (error) {
      console.error('停止客户端进程失败:', error)
      throw error
    }
  },

  // 列出所有进程
  async listProcesses() {
    try {
      const data = await api.get('/api/process/list')
      return data.processes || []
    } catch (error) {
      console.error('获取进程列表失败:', error)
      throw error
    }
  },

  // 获取进程状态
  async getProcessStatus(processId) {
    try {
      const data = await api.get('/api/process/status', { params: { process_id: processId } })
      return data
    } catch (error) {
      console.error('获取进程状态失败:', error)
      throw error
    }
  }
}
