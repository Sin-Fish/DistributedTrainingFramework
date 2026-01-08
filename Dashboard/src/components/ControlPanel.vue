<template>
  <div class="control-panel-container">
    <!-- 顶部导航栏 -->
    <div class="top-nav">
      <el-button 
        type="primary" 
        plain
        @click="$router.push('/')">
        <el-icon><ArrowLeft /></el-icon>
        返回监控面板
      </el-button>
    </div>
    
    <div class="panel-header">
      <h2>系统控制面板</h2>
      <div class="status-info">
        <el-tag :type="serverStatus === 'running' ? 'success' : (serverStatus === 'offline' ? 'danger' : 'warning')">
          {{ serverStatus === 'running' ? '服务器运行中' : (serverStatus === 'offline' ? '服务器未连接' : '服务器状态异常') }}
        </el-tag>
        <el-tag v-if="serverError" type="danger" size="small" style="margin-left: 10px;">
          {{ serverError }}
        </el-tag>
      </div>
    </div>

    <!-- 服务器控制 -->
    <el-card class="control-card" shadow="hover">
      <template #header>
        <div class="card-header">
          <el-icon :size="20"><Server /></el-icon>
          <span>服务器控制</span>
        </div>
      </template>
      
      <div class="control-section">
        <el-form :model="serverConfig" label-width="120px" size="default">
          <el-form-item label="监听地址">
            <el-input v-model="serverConfig.host" placeholder="0.0.0.0"></el-input>
          </el-form-item>
          <el-form-item label="监听端口">
            <el-input-number v-model="serverConfig.port" :min="1000" :max="65535"></el-input-number>
          </el-form-item>
          <el-form-item label="配置文件">
            <el-input v-model="serverConfig.configPath" placeholder="Framework/config/config.yaml"></el-input>
          </el-form-item>
        </el-form>
        
        <div class="button-group">
          <el-button 
            type="primary" 
            :loading="serverStarting"
            :disabled="serverStatus === 'running'"
            @click="startServer">
            <el-icon><VideoPlay /></el-icon>
            启动服务器
          </el-button>
          <el-button 
            type="danger"
            :disabled="serverStatus !== 'running'"
            @click="stopServer">
            <el-icon><VideoStop /></el-icon>
            停止服务器
          </el-button>
          <el-button @click="checkServerStatus">
            <el-icon><Refresh /></el-icon>
            检查状态
          </el-button>
        </div>
      </div>
    </el-card>

    <!-- 客户端控制 -->
    <el-card class="control-card" shadow="hover">
      <template #header>
        <div class="card-header">
          <el-icon :size="20"><Monitor /></el-icon>
          <span>客户端控制</span>
        </div>
      </template>
      
      <div class="control-section">
        <el-form :model="clientConfig" label-width="120px" size="default">
          <el-form-item label="客户端ID">
            <el-input v-model="clientConfig.clientId" placeholder="留空自动生成"></el-input>
          </el-form-item>
          <el-form-item label="服务器地址">
            <el-input v-model="clientConfig.serverUrl" placeholder="http://localhost:8000"></el-input>
          </el-form-item>
          <el-form-item label="数据路径">
            <el-input v-model="clientConfig.dataPath" placeholder="可选，留空使用插件数据集"></el-input>
          </el-form-item>
          <el-form-item label="配置文件">
            <el-input v-model="clientConfig.configPath" placeholder="Framework/config/config.yaml"></el-input>
          </el-form-item>
        </el-form>
        
        <div class="button-group">
          <el-button 
            type="primary" 
            :loading="clientStarting"
            @click="startClient">
            <el-icon><VideoPlay /></el-icon>
            启动客户端
          </el-button>
          <el-button @click="listClients">
            <el-icon><List /></el-icon>
            查看客户端列表
          </el-button>
        </div>
      </div>
    </el-card>

    <!-- 训练控制 -->
    <el-card class="control-card" shadow="hover">
      <template #header>
        <div class="card-header">
          <el-icon :size="20"><Setting /></el-icon>
          <span>训练控制</span>
        </div>
      </template>
      
      <div class="control-section">
        <div class="button-group">
          <el-button 
            type="primary" 
            :loading="trainingStarting"
            :disabled="serverStatus !== 'running'"
            @click="startTraining">
            <el-icon><VideoPlay /></el-icon>
            开始训练
          </el-button>
          <el-button 
            @click="aggregateModels"
            :disabled="serverStatus !== 'running'">
            <el-icon><Connection /></el-icon>
            触发模型聚合
          </el-button>
        </div>
      </div>
    </el-card>

    <!-- 运行中的进程 -->
    <el-card class="control-card" shadow="hover">
      <template #header>
        <div class="card-header">
          <el-icon :size="20"><Document /></el-icon>
          <span>运行中的进程</span>
        </div>
      </template>
      
      <el-table :data="runningProcesses" stripe style="width: 100%">
        <el-table-column prop="type" label="类型" width="100">
          <template #default="{ row }">
            <el-tag :type="row.type === 'server' ? 'success' : 'info'">
              {{ row.type === 'server' ? '服务器' : '客户端' }}
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="id" label="ID"></el-table-column>
        <el-table-column prop="status" label="状态" width="100">
          <template #default="{ row }">
            <el-tag :type="row.status === 'running' ? 'success' : 'warning'">
              {{ row.status === 'running' ? '运行中' : '已停止' }}
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="pid" label="进程ID" width="100"></el-table-column>
        <el-table-column label="操作" width="150">
          <template #default="{ row }">
            <el-button 
              size="small" 
              type="danger"
              @click="stopProcess(row)">
              停止
            </el-button>
          </template>
        </el-table-column>
      </el-table>
    </el-card>
  </div>
</template>

<script>
import { 
  Monitor as ServerIcon,  // Server 图标不存在，使用 Monitor 替代
  Monitor, 
  Setting, 
  Document, 
  VideoPlay, 
  TurnOff as VideoStopIcon,  // VideoStop 图标不存在，使用 TurnOff 替代
  Refresh, 
  List, 
  Link as ConnectionIcon, 
  ArrowLeft 
} from '@element-plus/icons-vue'
import api from '../services/api'

export default {
  name: 'ControlPanel',
  components: {
    Server: ServerIcon,
    Monitor,
    Setting,
    Document,
    VideoPlay,
    VideoStop: VideoStopIcon,
    Refresh,
    List,
    Connection: ConnectionIcon,
    ArrowLeft
  },
  data() {
    return {
      serverStatus: 'unknown', // running, stopped, unknown, offline
      serverError: null, // 服务器连接错误信息
      serverStarting: false,
      clientStarting: false,
      trainingStarting: false,
      serverConfig: {
        host: '0.0.0.0',
        port: 8000,
        configPath: 'Framework/config/config.yaml'
      },
      clientConfig: {
        clientId: '',
        serverUrl: 'http://localhost:8000',
        dataPath: '',
        configPath: 'Framework/config/config.yaml'
      },
      runningProcesses: []
    }
  },
  mounted() {
    this.checkServerStatus()
    this.loadRunningProcesses()
    // 定期检查服务器状态
    this.statusCheckInterval = setInterval(() => {
      this.checkServerStatus()
      this.loadRunningProcesses()
    }, 5000)
  },
  beforeUnmount() {
    if (this.statusCheckInterval) {
      clearInterval(this.statusCheckInterval)
    }
  },
  methods: {
    // 检查服务器状态
    async checkServerStatus() {
      try {
        const status = await api.getServerStatus()
        this.serverStatus = status.status === 'running' ? 'running' : (status.status === 'offline' ? 'offline' : 'stopped')
        this.serverError = status.error || null
        if (status.status === 'offline' || status.error) {
          console.warn('服务器连接异常:', status.error || '无法连接到服务器')
        }
      } catch (error) {
        this.serverStatus = 'offline'
        this.serverError = error.message || '无法连接到服务器，请检查服务器是否运行在 http://localhost:8000'
        console.error('检查服务器状态失败:', error)
      }
    },
    
    // 启动服务器
    async startServer() {
      this.serverStarting = true
      try {
        const result = await api.startServerProcess(
          this.serverConfig.host,
          this.serverConfig.port,
          this.serverConfig.configPath || undefined
        )
        
        if (result.status === 'started' || result.status === 'already_running') {
          this.serverStatus = 'running'
          this.$message.success(result.message || '服务器启动成功')
          this.loadRunningProcesses()
        } else {
          this.$message.error(result.message || '启动服务器失败')
        }
      } catch (error) {
        this.$message.error('启动服务器失败: ' + (error.response?.data?.detail || error.message))
      } finally {
        this.serverStarting = false
      }
    },
    
    // 停止服务器
    async stopServer() {
      try {
        const result = await api.stopServerProcess()
        if (result.status === 'stopped') {
          this.serverStatus = 'stopped'
          this.$message.success(result.message || '服务器已停止')
          this.loadRunningProcesses()
        } else {
          this.$message.error(result.message || '停止服务器失败')
        }
      } catch (error) {
        this.$message.error('停止服务器失败: ' + (error.response?.data?.detail || error.message))
      }
    },
    
    // 启动客户端
    async startClient() {
      this.clientStarting = true
      try {
        // 生成客户端ID
        const clientId = this.clientConfig.clientId || 
          `client_${new Date().toISOString().replace(/[:.]/g, '-').slice(0, -5)}`
        
        const result = await api.startClientProcess(
          clientId,
          this.clientConfig.serverUrl,
          this.clientConfig.dataPath || undefined,
          this.clientConfig.configPath || undefined
        )
        
        if (result.status === 'started' || result.status === 'already_running') {
          this.$message.success(result.message || '客户端启动成功')
          this.loadRunningProcesses()
          // 清空客户端ID输入框，方便下次使用
          if (!this.clientConfig.clientId) {
            this.clientConfig.clientId = ''
          }
        } else {
          this.$message.error(result.message || '启动客户端失败')
        }
      } catch (error) {
        this.$message.error('启动客户端失败: ' + (error.response?.data?.detail || error.message))
      } finally {
        this.clientStarting = false
      }
    },
    
    // 开始训练
    async startTraining() {
      this.trainingStarting = true
      try {
        const result = await this.$store.dispatch('startTraining')
        if (result.success) {
          this.$message.success('训练启动成功')
        } else {
          this.$message.error('启动训练失败: ' + (result.error || '未知错误'))
        }
      } catch (error) {
        const errorMessage = error.response?.data?.detail || error.response?.data?.message || error.message
        this.$message.error('启动训练失败: ' + errorMessage)
      } finally {
        this.trainingStarting = false
      }
    },
    
    // 触发模型聚合
    async aggregateModels() {
      try {
        const result = await this.$store.dispatch('aggregateModels')
        if (result.success) {
          this.$message.success('模型聚合已触发')
        } else {
          this.$message.error('模型聚合失败: ' + (result.error || '未知错误'))
        }
      } catch (error) {
        this.$message.error('模型聚合失败: ' + error.message)
      }
    },
    
    // 查看客户端列表
    async listClients() {
      try {
        await this.$store.dispatch('fetchClients')
        this.$message.success('客户端列表已更新')
      } catch (error) {
        this.$message.error('获取客户端列表失败: ' + error.message)
      }
    },
    
    // 加载运行中的进程
    async loadRunningProcesses() {
      try {
        const processes = await api.listProcesses()
        this.runningProcesses = processes
        
        // 更新服务器状态
        const serverProcess = processes.find(p => p.type === 'server' && p.status === 'running')
        this.serverStatus = serverProcess ? 'running' : 'stopped'
      } catch (error) {
        // 如果API不可用，使用本地状态
        console.warn('获取进程列表失败:', error)
        if (this.serverStatus === 'running') {
          const serverProcess = this.runningProcesses.find(p => p.type === 'server')
          if (!serverProcess) {
            this.runningProcesses.push({
              type: 'server',
              id: 'server',
              status: 'running',
              pid: 'N/A'
            })
          }
        } else {
          this.runningProcesses = this.runningProcesses.filter(p => p.type !== 'server')
        }
      }
    },
    
    // 停止进程
    stopProcess(process) {
      this.$confirm(`确认停止 ${process.type === 'server' ? '服务器' : '客户端'} ${process.id}?`, '提示', {
        confirmButtonText: '确定',
        cancelButtonText: '取消',
        type: 'warning'
      }).then(async () => {
        try {
          if (process.type === 'server') {
            await this.stopServer()
          } else {
            // 停止客户端
            const result = await api.stopClientProcess(process.id)
            if (result.status === 'stopped') {
              this.$message.success(result.message || '客户端已停止')
              this.loadRunningProcesses()
            } else {
              this.$message.error(result.message || '停止客户端失败')
            }
          }
        } catch (error) {
          this.$message.error('停止进程失败: ' + (error.response?.data?.detail || error.message))
        }
      }).catch(() => {})
    }
  }
}
</script>

<style lang="scss" scoped>
.control-panel-container {
  min-height: 100vh;
  background: linear-gradient(135deg, #f5f7fa 0%, #ffffff 100%);
  padding: vars.$double-spacing;
  max-width: 1200px;
  margin: 0 auto;
  padding-bottom: vars.$double-spacing * 2;

  .top-nav {
    margin-bottom: vars.$base-spacing;
  }

  .panel-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: vars.$double-spacing;
    padding-bottom: vars.$base-spacing;
    border-bottom: 2px solid #e4e7ed;

    h2 {
      margin: 0;
      font-size: 1.8rem;
      font-weight: 600;
      color: #303133;
    }
  }

  .control-card {
    margin-bottom: vars.$double-spacing;

    .card-header {
      display: flex;
      align-items: center;
      gap: vars.$base-spacing;
      font-weight: 600;
      color: #303133;
    }

    .control-section {
      .button-group {
        display: flex;
        gap: vars.$base-spacing;
        margin-top: vars.$base-spacing;
      }
    }
  }
}
</style>
