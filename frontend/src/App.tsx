import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { Footer } from './components/Footer';
import { Navbar } from './components/Navbar';
import { ProtectedRoute } from './components/ProtectedRoute';
import { AuthProvider } from './context/AuthContext';
import { AboutPage } from './pages/AboutPage';
import { AudioDetectionPage } from './pages/AudioDetectionPage';
import { AdminAnalyticsPage } from './pages/AdminAnalyticsPage';
import { AdminDashboardPage } from './pages/AdminDashboardPage';
import { AdminModelsPage } from './pages/AdminModelsPage';
import { AdminUsersPage } from './pages/AdminUsersPage';
import { BenchmarksPage } from './pages/BenchmarksPage';
import { BulkDetectionPage } from './pages/BulkDetectionPage';
import { CasesPage } from './pages/CasesPage';
import { ContactPage } from './pages/ContactPage';
import { DetectionResultPage } from './pages/DetectionResultPage';
import { ExplainableAIPage } from './pages/ExplainableAIPage';
import { FeaturesPage } from './pages/FeaturesPage';
import { ForgotPasswordPage } from './pages/ForgotPasswordPage';
import { HistoryPage } from './pages/HistoryPage';
import { ImageDetectionPage } from './pages/ImageDetectionPage';
import { LandingPage } from './pages/LandingPage';
import { LoginPage } from './pages/LoginPage';
import { MultimodalPage } from './pages/MultimodalPage';
import { PrivacyPage } from './pages/PrivacyPage';
import { ProfilePage } from './pages/ProfilePage';
import { ProvenancePage } from './pages/ProvenancePage';
import { RegisterPage } from './pages/RegisterPage';
import { ReportsPage } from './pages/ReportsPage';
import { RobustnessPage } from './pages/RobustnessPage';
import { UserDashboardPage } from './pages/UserDashboardPage';
import { VideoDetectionPage } from './pages/VideoDetectionPage';

function App() {
  return (
    <AuthProvider>
      <BrowserRouter>
        <div className="flex min-h-screen flex-col bg-obsidian text-slate-100">
          <Navbar />
          <div className="flex-1">
            <Routes>
              {/* Public Pages */}
              <Route path="/" element={<LandingPage />} />
              <Route path="/about" element={<AboutPage />} />
              <Route path="/features" element={<FeaturesPage />} />
              <Route path="/explainable-ai" element={<ExplainableAIPage />} />
              <Route path="/contact" element={<ContactPage />} />
              <Route path="/privacy" element={<PrivacyPage />} />

              {/* Auth Pages */}
              <Route path="/login" element={<LoginPage />} />
              <Route path="/register" element={<RegisterPage />} />
              <Route path="/forgot-password" element={<ForgotPasswordPage />} />

              {/* Protected User Pages */}
              <Route
                path="/detect/image"
                element={
                  <ProtectedRoute>
                    <ImageDetectionPage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/detect/video"
                element={
                  <ProtectedRoute>
                    <VideoDetectionPage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/detect/audio"
                element={
                  <ProtectedRoute>
                    <AudioDetectionPage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/multimodal"
                element={
                  <ProtectedRoute>
                    <MultimodalPage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/provenance"
                element={
                  <ProtectedRoute>
                    <ProvenancePage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/benchmarks"
                element={
                  <ProtectedRoute>
                    <BenchmarksPage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/robustness"
                element={
                  <ProtectedRoute>
                    <RobustnessPage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/cases"
                element={
                  <ProtectedRoute>
                    <CasesPage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/bulk"
                element={
                  <ProtectedRoute>
                    <BulkDetectionPage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/dashboard"
                element={
                  <ProtectedRoute>
                    <UserDashboardPage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/history"
                element={
                  <ProtectedRoute>
                    <HistoryPage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/results/:id"
                element={
                  <ProtectedRoute>
                    <DetectionResultPage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/reports"
                element={
                  <ProtectedRoute>
                    <ReportsPage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/profile"
                element={
                  <ProtectedRoute>
                    <ProfilePage />
                  </ProtectedRoute>
                }
              />

              {/* Administrator-Only Pages */}
              <Route
                path="/admin"
                element={
                  <ProtectedRoute adminOnly>
                    <AdminDashboardPage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/admin/users"
                element={
                  <ProtectedRoute adminOnly>
                    <AdminUsersPage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/admin/models"
                element={
                  <ProtectedRoute adminOnly>
                    <AdminModelsPage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/admin/analytics"
                element={
                  <ProtectedRoute adminOnly>
                    <AdminAnalyticsPage />
                  </ProtectedRoute>
                }
              />

              <Route path="*" element={<Navigate to="/" replace />} />
            </Routes>
          </div>
          <Footer />
        </div>
      </BrowserRouter>
    </AuthProvider>
  );
}

export default App;
