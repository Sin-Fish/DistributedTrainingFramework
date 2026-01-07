<template>
  <div class="client-list-container">
    <h2>分布式训练节点状态</h2>
    
    <!-- 服务器状态卡片 -->
    <el-card class="server-card">
      <div class="server-info">
        <div class="info-left">
          <h3>{{ serverStatus.name }}</h3>
          <div class="status-tag">
            <el-tag 
              :type="getStatusType(serverStatus.status)" 
              size="small">
              {{ getStatusText(serverStatus.status) }}
            </el-tag>
          </div>
        </div>
        <div class="info-right">
          <div class="metrics">
            <div class="metric-item">
              <span class="label">Loss:</span>
              <span class="value">{{ serverStatus.loss.toFixed(4) }}</span>
            </div>
            <div class="metric-item">
              <span class="label">Accuracy:</span>
              <span class="value">{{ (serverStatus.accuracy * 100).toFixed(2) }}%</span>
            </div>
            <div class="metric-item">
              <span class="label">Epoch:</span>
              <span class="value">{{ serverStatus.epoch }}</span>
            </div>
            <div class="metric-item">
              <span class="label">Rounds:</span>
              <span class="value">{{ serverStatus.trainingRound }}</span>
            </div>
            <div class="metric-item">
              <span class="label">Clients:</span>
              <span class="value">{{ serverStatus.clients }}</span>
            </div>
          </div>
          <el-button 
            type="primary" 
            @click="goToClientDetail(serverStatus.id)"
            class="detail-btn">
            查看详情
          </el-button>
        </div>
      </div>
    </el-card>
    
    <!-- 客户端列表 -->
    <el-table 
      :data="clients" 
      stripe 
      style="width: 100%"
      @row-click="handleRowClick">
      <el-table-column prop="name" label="客户端名称" width="200"></el-table-column>
      <el-table-column label="状态" width="120">
        <template #default="{ row }">
          <el-tag :type="getStatusType(row.status)">
            {{ getStatusText(row.status) }}
          </el-tag>
        </template>
      </el-table-column>
      <el-table-column prop="loss" label="Loss" width="120">
        <template #default="{ row }">
          {{ row.loss ? row.loss.toFixed(4) : '-' }}
        </template>
      </el-table-column>
      <el-table-column label="Accuracy" width="120">
        <template #default="{ row }">
          {{ row.accuracy ? (row.accuracy * 100).toFixed(2) + '%' : '-' }}
        </template>
      </el-table-column>
      <el-table-column prop="epoch" label="Epoch" width="100"></el-table-column>
      <el-table-column prop="trainingRound" label="训练轮次" width="100"></el-table-column>
      <el-table-column prop="dataAmount" label="数据量" width="100"></el-table-column>
      <el-table-column label="操作" width="150">
        <template #default="{ row }">
          <el-button 
            size="small" 
            @click.stop="goToClientDetail(row.id)">
            详情
          </el-button>
        </template>
      </el-table-column>
    </el-table>
  </div>
</template>

<script>
import { mapState } from 'vuex'

export default {
  name: 'ClientList',
  computed: {
    ...mapState(['serverStatus', 'clients'])
  },
  methods: {
    getStatusType(status) {
      switch(status) {
        case 'running':
        case 'training':
          return 'success'
        case 'idle':
          return 'info'
        case 'paused':
          return 'warning'
        case 'offline':
          return 'danger'
        default:
          return 'info'
      }
    },
    getStatusText(status) {
      switch(status) {
        case 'running':
          return '运行中'
        case 'training':
          return '训练中'
        case 'idle':
          return '空闲'
        case 'paused':
          return '暂停'
        case 'offline':
          return '离线'
        default:
          return status
      }
    },
    goToClientDetail(id) {
      this.$router.push(`/client/${id}`)
    },
    handleRowClick(row) {
      this.goToClientDetail(row.id)
    }
  }
}
</script>

<style lang="scss" scoped>
@use "@/styles/variables" as vars;

.client-list-container {
  max-width: 1200px;
  margin: 0 auto;

  h2 {
    margin-bottom: vars.$base-spacing;
  }

  .server-card {
    margin-bottom: vars.$base-spacing;

    .server-info {
      display: flex;
      justify-content: space-between;
      align-items: center;

      .info-left {
        display: flex;
        align-items: center;
        gap: calc(vars.$base-spacing * 0.9);

        h3 {
          margin: 0;
        }
      }

      .info-right {
        display: flex;
        align-items: center;
        gap: vars.$double-spacing;

        .metrics {
          display: flex;
          gap: vars.$double-spacing;

          .metric-item {
            text-align: center;

            .label {
              font-size: 12px;
              color: #909399;
            }

            .value {
              display: block;
              font-weight: bold;
              font-size: 16px;
              color: #303133;
            }
          }
        }

        .detail-btn {
          margin-left: vars.$base-spacing / 2;
        }
      }
    }
  }

  .el-table {
    border-radius: vars.$border-radius-base;
    overflow: hidden;
  }
}
</style>