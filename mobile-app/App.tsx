
import { useEffect, useRef, useState } from 'react';
import { StatusBar } from 'expo-status-bar';
import * as Speech from 'expo-speech';
import AsyncStorage from '@react-native-async-storage/async-storage';
import { StyleSheet, Text, View, Pressable, TextInput } from 'react-native';
import {
  connectToBackend,
  GestureEvent,
} from './src/websocket';

export default function App() {
  const [status, setStatus] = useState('Waiting for connection');
  const [serverIp, setServerIp] = useState('10.255.191.170');
  const [serverIpInput, setServerIpInput] = useState('10.255.191.170');
  const [ipLoaded, setIpLoaded] = useState(false);
  useEffect(() => {
    const loadServerIp = async () => {
      try {
        const savedIp = await AsyncStorage.getItem('signbridge_server_ip');

        if (savedIp) {
          setServerIp(savedIp);
          setServerIpInput(savedIp);
        }
      } catch (error) {
        console.log('Could not load saved server IP:', error);
      } finally {
        setIpLoaded(true);
      }
    };

    loadServerIp();
  }, []);
  const [gesture, setGesture] = useState<GestureEvent | null>(null);
  const [history, setHistory] = useState<GestureEvent[]>([]);
  const lastEventId = useRef<number | null>(null);
  const lastSpokenText = useRef<string | null>(null);
  const idleTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const speakAgain = () => {
    if (gesture) {
      Speech.speak(gesture.text, {
        language: gesture.language,
        rate: 0.9,
      });
    }
  };

  const stopSpeaking = () => {
    Speech.stop();
  };
  const saveServerIp = async (ip: string) => {
    const cleanIp = ip.trim();

    if (!cleanIp) {
      setStatus('Please enter a server IP');
      return;
    }

    try {
      await AsyncStorage.setItem('signbridge_server_ip', cleanIp);
      setServerIpInput(cleanIp);
      setServerIp(cleanIp);
      console.log('Server IP saved:', cleanIp);
    } catch (error) {
      console.log('Could not save server IP:', error);
    }
  };
  const clearHistory = () => {
    setHistory([]);
  };


  useEffect(() => {
    if (!ipLoaded) return;
    const socket = connectToBackend(
      serverIp,
      (event) => {
        setGesture(event);
        if (idleTimer.current) {
          clearTimeout(idleTimer.current);
        }

        idleTimer.current = setTimeout(() => {
          setGesture(null);
        }, 5000);
        setHistory((previousHistory) => {
          if (previousHistory.some((item) => item.event_id === event.event_id)) {
            return previousHistory;
          }

          if (previousHistory[0]?.text === event.text) {
            return previousHistory;
          }

          return [event, ...previousHistory];
        });
        if (lastEventId.current !== null && event.event_id <= lastEventId.current) {
          return;
        }

        lastEventId.current = event.event_id;
        if (
          event.gesture === 'IDLE' ||
          event.gesture === 'OTHER' ||
          !event.text
        ) {
          return;
        }
        if (lastSpokenText.current === event.text) {
          return;
        }

        lastSpokenText.current = event.text;

        Speech.stop();

        Speech.speak(event.text, {
          language: event.language || 'en-IN',
          rate: 0.95,
        });
      },
      (connectionStatus) => setStatus(connectionStatus)
    );

    return () => {
      socket.close();
      Speech.stop();

      if (idleTimer.current) {
        clearTimeout(idleTimer.current);
      }
    };
  }, [ipLoaded, serverIp]);


  return (
    <View style={styles.container}>
      <StatusBar style="light" />

      <Text style={styles.logo}>SignBridge AI</Text>

      <Text style={styles.subtitle}>
        Indian Sign Language to Text and Speech
      </Text>
      <View style={styles.card}>
        <Text style={styles.heading}>Backend Server IP</Text>

        <TextInput
          style={styles.description}
          value={serverIpInput}
          onChangeText={setServerIpInput}
          placeholder="Enter laptop IP address"
          placeholderTextColor="#999"
          keyboardType="numeric"
          autoCapitalize="none"
        />

        <Pressable
          style={styles.button}
          onPress={() => saveServerIp(serverIpInput)}
        >
          <Text style={styles.buttonText}>Save Server IP</Text>
        </Pressable>
      </View>

      <View style={styles.card}>
        <Text style={styles.status}>● {status}</Text>
        {gesture && gesture.data_source !== 'genuine_isl_glove' && (
          <Text style={{ color: '#FF9800', fontWeight: 'bold', marginBottom: 10 }}>
            SIMULATION MODE — NOT GENUINE ISL
          </Text>
        )}
        <Text style={styles.heading}>Recognized Sign</Text>

        <Text style={styles.gesture}>
          {gesture ? gesture.text : '---'}
        </Text>

        <Text style={styles.description}>
          {gesture
            ? `Confidence: ${(gesture.confidence * 100).toFixed(1)}%`
            : 'Waiting for a gesture event...'}
        </Text>
      </View>
      <View style={styles.buttonContainer}>
        <Pressable style={styles.button} onPress={speakAgain}>
          <Text style={styles.buttonText}>Speak Again</Text>
        </Pressable>

        <Pressable style={styles.button} onPress={stopSpeaking}>
          <Text style={styles.buttonText}>Stop Speaking</Text>
        </Pressable>
      </View>
      <View style={styles.historyCard}>
        <Text style={styles.historyTitle}>Gesture History</Text>
        <Pressable style={styles.clearButton} onPress={clearHistory}>
          <Text style={styles.clearButtonText}>Clear History</Text>
        </Pressable>

        {history.length === 0 ? (
          <Text style={styles.historyEmpty}>No gestures yet</Text>
        ) : (
          history.map((item) => (
            <Text key={item.event_id} style={styles.historyItem}>
              {item.text} - {(item.confidence * 100).toFixed(1)}%
            </Text>
          ))
        )}
      </View>
      <Text style={styles.footer}>
        Making communication easier for everyone.
      </Text>
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: '#101827',
    alignItems: 'center',
    justifyContent: 'center',
    padding: 24,
  },
  logo: {
    color: '#FFFFFF',
    fontSize: 32,
    fontWeight: 'bold',
    marginBottom: 10,
  },
  subtitle: {
    color: '#AAB7CC',
    fontSize: 15,
    textAlign: 'center',
    marginBottom: 40,
  },
  card: {
    width: '100%',
    backgroundColor: '#1E293B',
    borderRadius: 20,
    padding: 25,
    alignItems: 'center',
  },
  status: {
    color: '#FBBF24',
    fontSize: 14,
    marginBottom: 35,
  },
  heading: {
    color: '#AAB7CC',
    fontSize: 16,
  },
  gesture: {
    color: '#FFFFFF',
    fontSize: 48,
    fontWeight: 'bold',
    marginVertical: 15,
  },
  description: {
    color: '#AAB7CC',
    fontSize: 14,
    textAlign: 'center',
  },
  footer: {
    color: '#64748B',
    fontSize: 12,
    marginTop: 35,
    textAlign: 'center',
  },
  buttonContainer: {
    flexDirection: 'row',
    gap: 12,
    marginTop: 20,
  },
  button: {
    backgroundColor: '#2563EB',
    paddingVertical: 14,
    paddingHorizontal: 18,
    borderRadius: 10,
  },
  buttonText: {
    color: '#FFFFFF',
    fontSize: 14,
    fontWeight: 'bold',
  },
  historyCard: {
    width: '100%',
    backgroundColor: '#1E293B',
    borderRadius: 15,
    padding: 18,
    marginTop: 20,
  },
  historyTitle: {
    color: '#FFFFFF',
    fontSize: 18,
    fontWeight: 'bold',
    marginBottom: 12,
  },
  historyEmpty: {
    color: '#AAB7CC',
    fontSize: 14,
  },
  historyItem: {
    color: '#FFFFFF',
    fontSize: 14,
    paddingVertical: 6,
  },
  clearButton: {
    backgroundColor: '#DC2626',
    padding: 10,
    borderRadius: 8,
    alignItems: 'center',
    marginBottom: 12,
  },
  clearButtonText: {
    color: '#FFFFFF',
    fontSize: 13,
    fontWeight: 'bold',
  },
});
