import { createStore } from 'vuex'

export default createStore({
  state: {
    serverStatus: {
      id: 'server',
      name: '服务器',
      status: 'running',
      loss: 0.25,
      accuracy: 0.92,
      epoch: 15,
      trainingRound: 3,
      clients: 5
    },
    clients: [
      {
        id: 'client-1',
        name: '客户端 #1',
        status: 'training',
        loss: 0.32,
        accuracy: 0.87,
        epoch: 12,
        trainingRound: 3,
        dataAmount: 5000
      },
      {
        id: 'client-2',
        name: '客户端 #2',
        status: 'idle',
        loss: 0.28,
        accuracy: 0.89,
        epoch: 10,
        trainingRound: 3,
        dataAmount: 4800
      },
      {
        id: 'client-3',
        name: '客户端 #3',
        status: 'paused',
        loss: 0.41,
        accuracy: 0.76,
        epoch: 8,
        trainingRound: 2,
        dataAmount: 5200
      },
      {
        id: 'client-4',
        name: '客户端 #4',
        status: 'training',
        loss: 0.25,
        accuracy: 0.91,
        epoch: 14,
        trainingRound: 3,
        dataAmount: 4900
      },
      {
        id: 'client-5',
        name: '客户端 #5',
        status: 'offline',
        loss: 0.0,
        accuracy: 0.0,
        epoch: 0,
        trainingRound: 0,
        dataAmount: 5100
      }
    ]
  },
  mutations: {
  },
  actions: {
  },
  modules: {
  }
})