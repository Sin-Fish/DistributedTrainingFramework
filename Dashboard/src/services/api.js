/**
 * API服务
 * 封装所有与后端API的交互
 */
import axios from 'axios'

// 训练服务器 API 实例（通过 Vue 代理访问，避免 CORS）
const trainingApi = axios.create({
  baseURL: process.env.VUE_APP_TRAINING_API_URL || '',  // 使用相对路径，通过代理
  timeout: 30000,
  headers: {
    'Content-Type': 'application/json'
  }
})

// 进程管理服务 API 实例（通过 Vue 代理访问，避免 CORS）
const processApi = axios.create({
  baseURL: process.env.VUE_APP_PROCESS_API_URL || '',  // 使用相对路径，通过代理
  timeout: 30000,
  headers: {
    'Content-Type': 'application/json'
  }
})

// 为了向后兼容，保留默认 api 实例（指向训练服务器）
const api = trainingApi

// 请求拦截器（训练服务器）
trainingApi.interceptors.request.use(
  config => {
    return config
  },
  error => {
    return Promise.reject(error)
  }
)

// 响应拦截器（训练服务器）
trainingApi.interceptors.response.use(
  response => {
    return response.data
  },
  error => {
    console.error('训练服务器API请求错误:', error)
    return Promise.reject(error)
  }
)

// 请求拦截器（进程管理服务）
processApi.interceptors.request.use(
  config => {
    return config
  },
  error => {
    return Promise.reject(error)
  }
)

// 响应拦截器（进程管理服务）
processApi.interceptors.response.use(
  response => {
    return response.data
  },
  error => {
    console.error('进程管理服务API请求错误:', error)
    return Promise.reject(error)
  }
)

// 为了向后兼容，保留默认拦截器
api.interceptors = trainingApi.interceptors

export default {
  // 获取服务器状态（训练服务器）
  async getServerStatus() {
    try {
      // 先尝试健康检查
      try {
        await trainingApi.get('/health')
      } catch (e) {
        console.warn('健康检查失败，服务器可能未运行:', e.message)
      }
      
      // 先尝试获取详细状态
      let data
      try {
        data = await trainingApi.get('/api/system/status')
      } catch (e) {
        console.warn('详细状态接口失败，尝试基础接口:', e.message)
        // 如果详细状态接口不存在，使用基础接口
        try {
          data = await trainingApi.get('/')
        } catch (e2) {
          console.error('基础接口也失败，服务器可能未运行:', e2.message)
          // 返回默认状态，表示服务器未连接
          return {
            id: 'server',
            name: '服务器',
            status: 'offline',
            loss: 0,
            accuracy: 0,
            epoch: 0,
            trainingRound: 0,
            clients: 0,
            trainingQueueSize: 0,
            error: '无法连接到服务器，请检查服务器是否运行'
          }
        }
      }
      
      return {
        id: 'server',
        name: '服务器',
        status: data.status === '运行中' || data.status === 'running' ? 'running' : (data.status === 'error' ? 'error' : 'idle'),
        loss: data.aggregated_loss || 0,
        accuracy: data.aggregated_accuracy || 0,
        epoch: 0, // 服务器不跟踪epoch
        trainingRound: data.current_round || 0,
        clients: data.client_count || 0,
        trainingQueueSize: data.training_queue_size || 0,
        error: data.error || null
      }
    } catch (error) {
      console.error('获取服务器状态失败:', error)
      // 返回离线状态而不是抛出错误
      return {
        id: 'server',
        name: '服务器',
        status: 'offline',
        loss: 0,
        accuracy: 0,
        epoch: 0,
        trainingRound: 0,
        clients: 0,
        trainingQueueSize: 0,
        error: error.message || '无法连接到服务器'
      }
    }
  },

  // 获取所有客户端
  async getClients() {
    try {
      const data = await trainingApi.get('/api/system/clients')
      // 服务器返回格式: { clients_info: [...] } 或直接是数组
      let clientsArray = []
      if (Array.isArray(data)) {
        clientsArray = data
      } else if (data && data.clients_info && Array.isArray(data.clients_info)) {
        // 服务器返回 { clients_info: [...] } 格式
        clientsArray = data.clients_info
      } else if (data && typeof data === 'object') {
        // 如果是对象字典格式（旧格式），转换为数组
        clientsArray = Object.keys(data).map(clientId => {
          const clientInfo = data[clientId]
          return {
            id: clientId,
            ...clientInfo
          }
        })
      }
      
      // 格式化客户端数据
      const clients = clientsArray.map(clientInfo => {
        return {
          id: clientInfo.id || clientInfo.client_id,
          name: `客户端 ${(clientInfo.id || clientInfo.client_id).split('_').pop() || clientInfo.id || clientInfo.client_id}`,
          status: clientInfo.status || 'idle',
          display_status: clientInfo.display_status || clientInfo.status || 'idle', // 使用显示状态
          loss: clientInfo.loss || 0,
          accuracy: clientInfo.accuracy || 0,
          epoch: clientInfo.epoch || 0,
          trainingRound: clientInfo.training_round || 0,
          dataAmount: clientInfo.sample_count || 0,
          lastSeen: clientInfo.last_seen || '',
          progress: clientInfo.progress || 0,
          registeredAt: clientInfo.registered_at || '',
          in_queue: clientInfo.in_queue || false,
          dataset_type: clientInfo.dataset_type || ''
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
  
  // 启动服务器进程（使用进程管理服务）
  async startServerProcess(host = '0.0.0.0', port = 8000, configPath = null) {
    try {
      const params = { host, port }
      if (configPath) params.config_path = configPath
      const data = await processApi.post('/api/process/server/start', null, { params })
      return data
    } catch (error) {
      console.error('启动服务器进程失败:', error)
      throw error
    }
  },

  // 停止服务器进程（使用进程管理服务）
  async stopServerProcess() {
    try {
      const data = await processApi.post('/api/process/server/stop')
      return data
    } catch (error) {
      console.error('停止服务器进程失败:', error)
      throw error
    }
  },

  // 启动客户端进程（使用进程管理服务）
  async startClientProcess(clientId, serverUrl, dataPath = null, configPath = null) {
    try {
      const params = { client_id: clientId, server_url: serverUrl }
      if (dataPath) params.data_path = dataPath
      if (configPath) params.config_path = configPath
      const data = await processApi.post('/api/process/client/start', null, { params })
      return data
    } catch (error) {
      console.error('启动客户端进程失败:', error)
      throw error
    }
  },

  // 停止客户端进程（使用进程管理服务）
  async stopClientProcess(clientId) {
    try {
      const data = await processApi.post('/api/process/client/stop', null, { params: { client_id: clientId } })
      return data
    } catch (error) {
      console.error('停止客户端进程失败:', error)
      throw error
    }
  },

  // 列出所有进程（使用进程管理服务）
  async listProcesses() {
    try {
      const data = await processApi.get('/api/process/list')
      return data.processes || []
    } catch (error) {
      console.error('获取进程列表失败:', error)
      throw error
    }
  },

  // 获取进程状态（使用进程管理服务）
  async getProcessStatus(processId) {
    try {
      const data = await processApi.get('/api/process/status', { params: { process_id: processId } })
      return data
    } catch (error) {
      console.error('获取进程状态失败:', error)
      throw error
    }
  }
}
