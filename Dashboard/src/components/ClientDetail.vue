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
            <!-- 服务器操作：开始训练 -->
            <el-button 
              v-if="clientId === 'server'"
              type="primary" 
              :loading="isStartingTraining"
              @click="handleStartTraining">
              <el-icon><VideoPlay /></el-icon>
              开始训练
            </el-button>
            <!-- 客户端操作：暂停/停止（暂时不实现） -->
            <el-button 
              v-if="clientId !== 'server'"
              @click="handlePauseTraining"
              :disabled="clientInfo?.status !== 'training'">
              <el-icon><VideoPause /></el-icon>
              暂停训练
            </el-button>
            <el-button 
              v-if="clientId !== 'server'"
              @click="handleStopTraining"
              :disabled="clientInfo?.status === 'offline'">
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
            <div class="value">{{ clientInfo?.lastSeen ? new Date(clientInfo.lastSeen).toLocaleString() : '-' }}</div>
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
          <div id="loss-chart" style="width: 100%; height: 300px;"></div>
        </div>
        <div class="chart-placeholder">
          <div id="accuracy-chart" style="width: 100%; height: 300px;"></div>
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
import * as echarts from 'echarts'
import api from '../services/api'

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
      trainingHistory: [],
      lossChart: null,
      accuracyChart: null,
      isStartingTraining: false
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
  watch: {
    clientId() {
      // 当选择的客户端改变时，重新初始化图表
      this.$nextTick(() => {
        this.initCharts()
      })
    },
    clientInfo: {
      handler(newVal) {
        if (newVal) {
          // 更新训练历史
          this.updateTrainingHistory(newVal)
          // 更新图表
          this.updateCharts()
        }
      },
      deep: true
    }
  },
  mounted() {
    this.initCharts()
  },
  beforeUnmount() {
    // 销毁图表实例
    if (this.lossChart) {
      this.lossChart.dispose()
    }
    if (this.accuracyChart) {
      this.accuracyChart.dispose()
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
    },
    // 初始化图表
    initCharts() {
      this.$nextTick(() => {
        // 初始化Loss图表
        const lossContainer = document.getElementById('loss-chart')
        if (lossContainer && !this.lossChart) {
          this.lossChart = echarts.init(lossContainer)
        }
        
        // 初始化Accuracy图表
        const accuracyContainer = document.getElementById('accuracy-chart')
        if (accuracyContainer && !this.accuracyChart) {
          this.accuracyChart = echarts.init(accuracyContainer)
        }
        
        this.updateCharts()
      })
    },
    // 更新图表
    updateCharts() {
      if (!this.clientInfo || this.trainingHistory.length === 0) {
        // 如果没有数据，显示空图表
        if (this.lossChart) {
          this.lossChart.setOption({
            title: {
              text: '训练损失',
              left: 'center',
              textStyle: { fontSize: 14 }
            },
            xAxis: { type: 'category', data: [] },
            yAxis: { type: 'value', name: 'Loss' },
            series: [{ data: [], type: 'line' }]
          })
        }
        if (this.accuracyChart) {
          this.accuracyChart.setOption({
            title: {
              text: '准确率',
              left: 'center',
              textStyle: { fontSize: 14 }
            },
            xAxis: { type: 'category', data: [] },
            yAxis: { type: 'value', name: 'Accuracy (%)', max: 100 },
            series: [{ data: [], type: 'line' }]
          })
        }
        return
      }
      
      const epochs = this.trainingHistory.map(h => h.epoch)
      const losses = this.trainingHistory.map(h => h.loss)
      const accuracies = this.trainingHistory.map(h => h.accuracy * 100)
      
      // 更新Loss图表
      if (this.lossChart) {
        this.lossChart.setOption({
          title: {
            text: '训练损失',
            left: 'center',
            textStyle: { fontSize: 14 }
          },
          tooltip: {
            trigger: 'axis'
          },
          xAxis: {
            type: 'category',
            data: epochs,
            name: 'Epoch'
          },
          yAxis: {
            type: 'value',
            name: 'Loss'
          },
          series: [{
            data: losses,
            type: 'line',
            smooth: true,
            itemStyle: { color: '#409EFF' },
            areaStyle: {
              color: {
                type: 'linear',
                x: 0,
                y: 0,
                x2: 0,
                y2: 1,
                colorStops: [{
                  offset: 0, color: 'rgba(64, 158, 255, 0.3)'
                }, {
                  offset: 1, color: 'rgba(64, 158, 255, 0.1)'
                }]
              }
            }
          }]
        })
      }
      
      // 更新Accuracy图表
      if (this.accuracyChart) {
        this.accuracyChart.setOption({
          title: {
            text: '准确率',
            left: 'center',
            textStyle: { fontSize: 14 }
          },
          tooltip: {
            trigger: 'axis',
            formatter: '{b}: {c}%'
          },
          xAxis: {
            type: 'category',
            data: epochs,
            name: 'Epoch'
          },
          yAxis: {
            type: 'value',
            name: 'Accuracy (%)',
            max: 100
          },
          series: [{
            data: accuracies,
            type: 'line',
            smooth: true,
            itemStyle: { color: '#67C23A' },
            areaStyle: {
              color: {
                type: 'linear',
                x: 0,
                y: 0,
                x2: 0,
                y2: 1,
                colorStops: [{
                  offset: 0, color: 'rgba(103, 194, 58, 0.3)'
                }, {
                  offset: 1, color: 'rgba(103, 194, 58, 0.1)'
                }]
              }
            }
          }]
        })
      }
    },
    // 更新训练历史
    updateTrainingHistory(clientInfo) {
      // 如果有新的训练数据，添加到历史记录
      if (clientInfo.epoch && clientInfo.loss !== undefined) {
        const existingIndex = this.trainingHistory.findIndex(h => h.epoch === clientInfo.epoch)
        const historyItem = {
          epoch: clientInfo.epoch,
          loss: clientInfo.loss,
          accuracy: clientInfo.accuracy || 0,
          timestamp: new Date().toLocaleString()
        }
        
        if (existingIndex !== -1) {
          this.trainingHistory[existingIndex] = historyItem
        } else {
          this.trainingHistory.push(historyItem)
        }
        
        // 只保留最近50条记录
        if (this.trainingHistory.length > 50) {
          this.trainingHistory.shift()
        }
        
        // 按epoch排序
        this.trainingHistory.sort((a, b) => a.epoch - b.epoch)
      }
    },
    // 开始训练
    async handleStartTraining() {
      if (this.isStartingTraining) return
      
      this.isStartingTraining = true
      try {
        const result = await this.$store.dispatch('startTraining')
        if (result.success) {
          this.$message.success('训练已启动')
        } else {
          this.$message.error('启动训练失败: ' + (result.error || '未知错误'))
        }
      } catch (error) {
        this.$message.error('启动训练失败: ' + error.message)
      } finally {
        this.isStartingTraining = false
      }
    },
    // 暂停训练（暂时不实现，需要后端支持）
    handlePauseTraining() {
      this.$message.info('暂停功能待实现')
    },
    // 停止训练（暂时不实现，需要后端支持）
    handleStopTraining() {
      this.$message.info('停止功能待实现')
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

        #loss-chart,
        #accuracy-chart {
          min-height: 300px;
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