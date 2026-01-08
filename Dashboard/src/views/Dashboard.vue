<template>
  <div id="dashboard">
    <el-container class="app-container">
      <!-- 头部 -->
      <el-header class="header">
        <div class="header-content">
          <h1>分布式训练监控面板</h1>
          <div class="header-actions">
            <el-button 
              type="primary" 
              plain
              @click="$router.push('/control')">
              <el-icon><Setting /></el-icon>
              控制面板
            </el-button>
            <el-tag type="info" size="small">系统运行中</el-tag>
          </div>
        </div>
      </el-header>
      
      <!-- 主体内容：左右分栏 -->
      <el-container class="main-container">
        <!-- 左侧：客户端列表 -->
        <el-aside class="sidebar" width="400px">
          <ClientList 
            :selected-client-id="selectedClientId"
            @select-client="handleSelectClient" />
        </el-aside>
        
        <!-- 右侧：客户端详情 -->
        <el-main class="detail-panel">
          <ClientDetail :client-id="selectedClientId" />
        </el-main>
      </el-container>
    </el-container>
  </div>
</template>

<script>
import ClientList from '../components/ClientList.vue'
import ClientDetail from '../components/ClientDetail.vue'
import { Setting } from '@element-plus/icons-vue'

export default {
  name: 'Dashboard',
  components: {
    ClientList,
    ClientDetail,
    Setting
  },
  data() {
    return {
      selectedClientId: null
    }
  },
  mounted() {
    // 应用启动时初始化数据
    this.$store.dispatch('refreshAll')
  },
  methods: {
    handleSelectClient(clientId) {
      this.selectedClientId = clientId
    }
  }
}
</script>

<style lang="scss" scoped>
#dashboard {
  font-family: 'Helvetica Neue', Helvetica, 'PingFang SC', 'Hiragino Sans GB', 'Microsoft YaHei', Arial, sans-serif;
  -webkit-font-smoothing: antialiased;
  -moz-osx-font-smoothing: grayscale;
  color: #2c3e50;
  height: 100vh;
  overflow: hidden;
}

.app-container {
  height: 100vh;
  display: flex;
  flex-direction: column;
}

.header {
  background: linear-gradient(135deg, #{vars.$primary-color} 0%, #66b1ff 100%);
  color: white;
  padding: 0 vars.$double-spacing;
  box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
  z-index: 100;
  
  .header-content {
    display: flex;
    justify-content: space-between;
    align-items: center;
    height: 100%;
    
    h1 {
      margin: 0;
      font-size: 1.5rem;
      font-weight: 600;
      letter-spacing: 0.5px;
    }
    
    .header-actions {
      display: flex;
      align-items: center;
      gap: vars.$base-spacing;
    }
  }
}

.main-container {
  flex: 1;
  overflow: hidden;
  display: flex;
}

.sidebar {
  background-color: #f5f7fa;
  border-right: 1px solid #e4e7ed;
  overflow-y: auto;
  padding: 0;
}

.detail-panel {
  padding: vars.$double-spacing;
  overflow-y: auto;
  background-color: #ffffff;
}
</style>
