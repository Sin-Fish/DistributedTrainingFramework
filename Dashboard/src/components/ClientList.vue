<template>
  <div class="client-list-container">
    <!-- 标题栏 -->
    <div class="list-header">
      <h2>节点列表</h2>
      <el-badge :value="clients.length" class="client-count-badge">
        <el-tag type="info" size="small">客户端</el-tag>
      </el-badge>
    </div>
    
    <!-- 服务器状态卡片 -->
    <el-card 
      class="server-card" 
      :class="{ active: selectedClientId === serverStatus.id }"
      @click="selectClient(serverStatus.id)"
      shadow="hover">
      <div class="server-info">
        <div class="server-icon">
          <el-icon :size="24"><Server /></el-icon>
        </div>
        <div class="server-content">
          <div class="server-title">
            <h3>{{ serverStatus.name }}</h3>
            <el-tag 
              :type="getStatusType(serverStatus.status)" 
              size="small"
              effect="dark">
              {{ getStatusText(serverStatus.status) }}
            </el-tag>
          </div>
          <div class="server-metrics">
            <div class="metric-badge">
              <span class="metric-label">Loss</span>
              <span class="metric-value">{{ serverStatus.loss.toFixed(4) }}</span>
            </div>
            <div class="metric-badge">
              <span class="metric-label">Acc</span>
              <span class="metric-value">{{ (serverStatus.accuracy * 100).toFixed(1) }}%</span>
            </div>
            <div class="metric-badge">
              <span class="metric-label">Clients</span>
              <span class="metric-value">{{ serverStatus.clients }}</span>
            </div>
          </div>
        </div>
      </div>
    </el-card>
    
    <!-- 客户端列表 -->
    <div class="clients-list">
      <div 
        v-for="client in clients" 
        :key="client.id"
        class="client-item"
        :class="{ active: selectedClientId === client.id }"
        @click="selectClient(client.id)">
        <div class="client-icon">
          <el-icon :size="20"><Monitor /></el-icon>
        </div>
        <div class="client-content">
          <div class="client-header">
            <span class="client-name">{{ client.name }}</span>
            <el-tag 
              :type="getStatusType(client.display_status || client.status)" 
              size="small"
              effect="plain">
              {{ getStatusText(client.display_status || client.status) }}
            </el-tag>
          </div>
          <div class="client-metrics">
            <span class="metric-text">
              Loss: <strong>{{ client.loss ? client.loss.toFixed(4) : '-' }}</strong>
            </span>
            <span class="metric-text">
              Acc: <strong>{{ client.accuracy ? (client.accuracy * 100).toFixed(1) + '%' : '-' }}</strong>
            </span>
          </div>
          <div class="client-footer">
            <span class="footer-text">Epoch {{ client.epoch }}</span>
            <span class="footer-text">Round {{ client.trainingRound }}</span>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>

<script>
import { mapState } from 'vuex'
import { Monitor } from '@element-plus/icons-vue'

export default {
  name: 'ClientList',
  components: {
    Server: Monitor,  // 使用 Monitor 作为 Server 图标
    Monitor
  },
  props: {
    selectedClientId: {
      type: String,
      default: null
    }
  },
  computed: {
    ...mapState(['serverStatus', 'clients', 'isLoading'])
  },
  mounted() {
    // 组件挂载时开始自动刷新
    this.$store.dispatch('startAutoRefresh', 3000)
  },
  beforeUnmount() {
    // 组件卸载时停止自动刷新
    this.$store.dispatch('stopAutoRefresh')
  },
  methods: {
    getStatusType(status) {
      switch(status) {
        case 'running':
        case '训练中':
          return 'success'
        case '等待调度':
        case 'ready':
          return 'warning'
        case '注册中':
          return 'info'
        case '未入列':
        case 'idle':
          return ''
        case '已完成':
        case 'finished':
          return 'success'
        case '离线':
        case 'offline':
        case 'unresponsive':
          return 'danger'
        case 'paused':
          return 'warning'
        default:
          return 'info'
      }
    },
    getStatusText(status) {
      // 如果已经是中文状态，直接返回
      if (typeof status === 'string' && /[\u4e00-\u9fa5]/.test(status)) {
        return status
      }
      
      switch(status) {
        case 'running':
          return '运行中'
        case 'training':
        case '训练中':
          return '训练中'
        case 'ready':
        case '等待调度':
          return '等待调度'
        case '注册中':
          return '注册中'
        case 'idle':
        case '未入列':
          return '未入列'
        case 'finished':
        case '已完成':
          return '已完成'
        case 'offline':
        case '离线':
          return '离线'
        case 'unresponsive':
          return '未响应'
        case 'paused':
          return '暂停'
        default:
          return status || '未知'
      }
    },
    selectClient(clientId) {
      this.$emit('select-client', clientId)
    }
  }
}
</script>

<style lang="scss" scoped>
.client-list-container {
  height: 100%;
  display: flex;
  flex-direction: column;
  background-color: #ffffff;

  .list-header {
    padding: vars.$double-spacing;
    border-bottom: 1px solid #e4e7ed;
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: linear-gradient(135deg, #f5f7fa 0%, #ffffff 100%);

    h2 {
      margin: 0;
      font-size: 1.2rem;
      font-weight: 600;
      color: #303133;
    }

    .client-count-badge {
      :deep(.el-badge__content) {
        background-color: #{vars.$primary-color};
      }
    }
  }

  .server-card {
    margin: vars.$base-spacing;
    border: 2px solid transparent;
    transition: all 0.3s ease;
    cursor: pointer;

    &:hover {
      transform: translateY(-2px);
      box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1);
    }

    &.active {
      border-color: #{vars.$primary-color};
      box-shadow: 0 0 0 2px rgba(64, 158, 255, 0.2);
    }

    .server-info {
      display: flex;
      gap: vars.$base-spacing;
      align-items: flex-start;

      .server-icon {
        width: 48px;
        height: 48px;
        border-radius: 50%;
        background: linear-gradient(135deg, #{vars.$primary-color} 0%, #66b1ff 100%);
        display: flex;
        align-items: center;
        justify-content: center;
        color: white;
        flex-shrink: 0;
      }

      .server-content {
        flex: 1;
        min-width: 0;

        .server-title {
          display: flex;
          justify-content: space-between;
          align-items: center;
          margin-bottom: calc(vars.$base-spacing / 2);

          h3 {
            margin: 0;
            font-size: 1rem;
            font-weight: 600;
            color: #303133;
          }
        }

        .server-metrics {
          display: flex;
          gap: calc(vars.$base-spacing / 2);
          flex-wrap: wrap;

          .metric-badge {
            display: flex;
            flex-direction: column;
            padding: calc(vars.$base-spacing / 4) calc(vars.$base-spacing / 2);
            background-color: #f5f7fa;
            border-radius: vars.$border-radius-base;
            min-width: 60px;

            .metric-label {
              font-size: 11px;
              color: #909399;
              margin-bottom: 2px;
            }

            .metric-value {
              font-size: 14px;
              font-weight: 600;
              color: #303133;
            }
          }
        }
      }
    }
  }

  .clients-list {
    flex: 1;
    overflow-y: auto;
    padding: 0 vars.$base-spacing vars.$base-spacing;

    .client-item {
      padding: vars.$base-spacing;
      margin-bottom: calc(vars.$base-spacing / 2);
      background-color: #ffffff;
      border: 2px solid #e4e7ed;
      border-radius: vars.$border-radius-base;
      cursor: pointer;
      transition: all 0.3s ease;

      &:hover {
        border-color: #{vars.$primary-color};
        box-shadow: 0 2px 8px rgba(64, 158, 255, 0.15);
        transform: translateX(4px);
      }

      &.active {
        border-color: #{vars.$primary-color};
        background: linear-gradient(90deg, rgba(64, 158, 255, 0.05) 0%, #ffffff 100%);
        box-shadow: 0 2px 8px rgba(64, 158, 255, 0.2);
      }

      display: flex;
      align-items: flex-start;

      .client-icon {
        width: 40px;
        height: 40px;
        border-radius: 50%;
        background-color: #f5f7fa;
        display: flex;
        align-items: center;
        justify-content: center;
        color: #{vars.$primary-color};
        flex-shrink: 0;
        margin-right: vars.$base-spacing;
      }

      .client-content {
        flex: 1;
        min-width: 0;

        .client-header {
          display: flex;
          justify-content: space-between;
          align-items: center;
          margin-bottom: calc(vars.$base-spacing / 2);

          .client-name {
            font-weight: 600;
            color: #303133;
            font-size: 0.95rem;
          }
        }

        .client-metrics {
          display: flex;
          gap: vars.$base-spacing;
          margin-bottom: calc(vars.$base-spacing / 2);
          font-size: 0.85rem;

          .metric-text {
            color: #606266;

            strong {
              color: #303133;
              font-weight: 600;
            }
          }
        }

        .client-footer {
          display: flex;
          gap: vars.$base-spacing;
          font-size: 0.8rem;
          color: #909399;

          .footer-text {
            padding: 2px 8px;
            background-color: #f5f7fa;
            border-radius: 4px;
          }
        }
      }
    }
  }
}
</style>