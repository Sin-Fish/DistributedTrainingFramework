<template>
  <div class="client-detail-container">
    <!-- 空状态 -->
    <div v-if="!clientId" class="empty-state">
      <el-empty description="请从左侧选择一个节点查看详情">
        <el-icon :size="64" style="color: #c0c4cc;"><InfoFilled /></el-icon>
      </el-empty>
    </div>
    
    <!-- 客户端详情 -->
    <div v-else>
      <div class="detail-header">
        <div class="header-left">
          <h2>{{ clientInfo ? clientInfo.name : '客户端详情' }}</h2>
          <el-tag 
            v-if="clientInfo"
            :type="getStatusType(clientInfo.status)" 
            size="large"
            effect="dark">
            {{ getStatusText(clientInfo.status) }}
          </el-tag>
        </div>
      </div>
      
      <el-card class="client-card" shadow="never">
        <div class="client-header">
          <div class="actions">
            <el-button type="primary">
              <el-icon><VideoPlay /></el-icon>
              开始训练
            </el-button>
            <el-button>
              <el-icon><VideoPause /></el-icon>
              暂停训练
            </el-button>
            <el-button>
              <el-icon><VideoStop /></el-icon>
              停止训练
            </el-button>
          </div>
        </div>
        
        <el-row :gutter="20" class="info-section">
        <el-col :span="6">
          <div class="info-item">
            <div class="label">Loss</div>
            <div class="value">{{ clientInfo?.loss ? clientInfo.loss.toFixed(4) : '-' }}</div>
          </div>
        </el-col>
        <el-col :span="6">
          <div class="info-item">
            <div class="label">Accuracy</div>
            <div class="value">{{ clientInfo?.accuracy ? (clientInfo.accuracy * 100).toFixed(2) + '%' : '-' }}</div>
          </div>
        </el-col>
        <el-col :span="6">
          <div class="info-item">
            <div class="label">Epoch</div>
            <div class="value">{{ clientInfo?.epoch || '-' }}</div>
          </div>
        </el-col>
        <el-col :span="6">
          <div class="info-item">
            <div class="label">训练轮次</div>
            <div class="value">{{ clientInfo?.trainingRound || '-' }}</div>
          </div>
        </el-col>
      </el-row>
      
      <el-row :gutter="20" class="info-section">
        <el-col :span="6">
          <div class="info-item">
            <div class="label">数据量</div>
            <div class="value">{{ clientInfo?.dataAmount || '-' }}</div>
          </div>
        </el-col>
        <el-col :span="6">
          <div class="info-item">
            <div class="label">ID</div>
            <div class="value">{{ clientInfo?.id || '-' }}</div>
          </div>
        </el-col>
        <el-col :span="12">
          <div class="info-item">
            <div class="label">最后更新</div>
            <div class="value">{{ new Date().toLocaleString() }}</div>
          </div>
        </el-col>
      </el-row>
    </el-card>
    
    <!-- 图表区域 -->
    <el-card class="chart-section">
      <div class="chart-header">
        <h3>训练指标图表</h3>
      </div>
      <div class="chart-container">
        <div class="chart-placeholder">
          <p>训练损失图表</p>
          <div class="placeholder-content">ECharts 图表将在这里显示</div>
        </div>
        <div class="chart-placeholder">
          <p>准确率图表</p>
          <div class="placeholder-content">ECharts 图表将在这里显示</div>
        </div>
      </div>
    </el-card>
    
    <!-- 历史记录 -->
    <el-card class="history-section">
      <div class="history-header">
        <h3>训练历史</h3>
      </div>
      <el-table 
        :data="trainingHistory" 
        stripe 
        style="width: 100%">
        <el-table-column prop="epoch" label="Epoch" width="100"></el-table-column>
        <el-table-column prop="loss" label="Loss" width="120">
          <template #default="{ row }">
            {{ row.loss.toFixed(4) }}
          </template>
        </el-table-column>
        <el-table-column prop="accuracy" label="Accuracy" width="150">
          <template #default="{ row }">
            {{ (row.accuracy * 100).toFixed(2) + '%' }}
          </template>
        </el-table-column>
        <el-table-column prop="timestamp" label="时间"></el-table-column>
      </el-table>
    </el-card>
    </div>
  </div>
</template>

<script>
import { mapState } from 'vuex'
import { InfoFilled, VideoPlay, VideoPause, VideoStop } from '@element-plus/icons-vue'

export default {
  name: 'ClientDetail',
  components: {
    InfoFilled,
    VideoPlay,
    VideoPause,
    VideoStop
  },
  props: {
    clientId: {
      type: String,
      default: null
    }
  },
  data() {
    return {
      trainingHistory: [
        { epoch: 1, loss: 0.8, accuracy: 0.45, timestamp: '2023-01-01 10:00:00' },
        { epoch: 2, loss: 0.65, accuracy: 0.58, timestamp: '2023-01-01 10:05:00' },
        { epoch: 3, loss: 0.52, accuracy: 0.67, timestamp: '2023-01-01 10:10:00' },
        { epoch: 4, loss: 0.42, accuracy: 0.75, timestamp: '2023-01-01 10:15:00' },
        { epoch: 5, loss: 0.35, accuracy: 0.82, timestamp: '2023-01-01 10:20:00' },
        { epoch: 6, loss: 0.29, accuracy: 0.86, timestamp: '2023-01-01 10:25:00' },
        { epoch: 7, loss: 0.26, accuracy: 0.89, timestamp: '2023-01-01 10:30:00' },
        { epoch: 8, loss: 0.24, accuracy: 0.91, timestamp: '2023-01-01 10:35:00' },
        { epoch: 9, loss: 0.22, accuracy: 0.92, timestamp: '2023-01-01 10:40:00' },
        { epoch: 10, loss: 0.21, accuracy: 0.93, timestamp: '2023-01-01 10:45:00' }
      ]
    }
  },
  computed: {
    ...mapState(['serverStatus', 'clients']),
    clientInfo() {
      if (!this.clientId) {
        return null;
      }
      if (this.clientId === 'server') {
        return this.serverStatus;
      }
      return this.clients.find(client => client.id === this.clientId);
    }
  },
  methods: {
    getStatusType(status) {
      switch(status) {
        case 'running':
        case 'training':
          return 'success';
        case 'idle':
          return 'info';
        case 'paused':
          return 'warning';
        case 'offline':
          return 'danger';
        default:
          return 'info';
      }
    },
    getStatusText(status) {
      switch(status) {
        case 'running':
          return '运行中';
        case 'training':
          return '训练中';
        case 'idle':
          return '空闲';
        case 'paused':
          return '暂停';
        case 'offline':
          return '离线';
        default:
          return status;
      }
    }
  }
}
</script>

<style lang="scss" scoped>
.client-detail-container {
  height: 100%;
  display: flex;
  flex-direction: column;

  .empty-state {
    height: 100%;
    display: flex;
    align-items: center;
    justify-content: center;
    background: linear-gradient(135deg, #f5f7fa 0%, #ffffff 100%);
    border-radius: vars.$border-radius-base;
  }

  .detail-header {
    margin-bottom: vars.$double-spacing;
    padding-bottom: vars.$base-spacing;
    border-bottom: 2px solid #e4e7ed;

    .header-left {
      display: flex;
      align-items: center;
      gap: vars.$base-spacing;

      h2 {
        margin: 0;
        font-size: 1.5rem;
        font-weight: 600;
        color: #303133;
      }
    }
  }

  .client-card {
    margin-bottom: vars.$base-spacing;

    .client-header {
      display: flex;
      justify-content: flex-end;
      align-items: center;
      margin-bottom: vars.$double-spacing;
      padding-bottom: vars.$base-spacing;
      border-bottom: 1px solid #e4e7ed;

      .actions {
        display: flex;
        gap: vars.$base-spacing;
      }
    }

    .info-section {
      margin-bottom: vars.$double-spacing;

      .info-item {
        padding: vars.$base-spacing;
        text-align: center;
        background: linear-gradient(135deg, #f5f7fa 0%, #ffffff 100%);
        border-radius: vars.$border-radius-base;
        border: 1px solid #e4e7ed;
        transition: all 0.3s ease;

        &:hover {
          transform: translateY(-2px);
          box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1);
          border-color: #{vars.$primary-color};
        }

        .label {
          font-size: 13px;
          color: #909399;
          margin-bottom: calc(vars.$base-spacing / 2);
          font-weight: 500;
        }

        .value {
          font-size: 20px;
          font-weight: 600;
          color: #303133;
        }
      }
    }
  }

  .chart-section {
    margin-bottom: vars.$base-spacing;

    .chart-header {
      margin-bottom: vars.$double-spacing;

      h3 {
        margin: 0;
        font-size: 1.2rem;
        font-weight: 600;
        color: #303133;
      }
    }

    .chart-container {
      display: flex;
      gap: vars.$double-spacing;

      .chart-placeholder {
        flex: 1;
        padding: vars.$base-spacing;
        text-align: center;
        background: linear-gradient(135deg, #f5f7fa 0%, #ffffff 100%);
        border-radius: vars.$border-radius-base;
        border: 1px solid #e4e7ed;

        p {
          margin: 0 0 vars.$base-spacing 0;
          font-weight: 600;
          color: #606266;
        }

        .placeholder-content {
          height: 300px;
          display: flex;
          align-items: center;
          justify-content: center;
          background-color: white;
          border: 2px dashed #dcdfe6;
          border-radius: vars.$border-radius-base;
          color: #909399;
          font-size: 14px;
        }
      }
    }
  }

  .history-section {
    .history-header {
      margin-bottom: vars.$double-spacing;

      h3 {
        margin: 0;
        font-size: 1.2rem;
        font-weight: 600;
        color: #303133;
      }
    }
  }
}
</style>