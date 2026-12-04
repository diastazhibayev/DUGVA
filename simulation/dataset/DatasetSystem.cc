// Simulation-time kinematic targets and independent measured world poses.
#include <atomic>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <sstream>
#include <iomanip>
#include <zlib.h>
#include <gz/rendering/RenderingIface.hh>
#include <gz/rendering/Scene.hh>
#include <gz/rendering/Camera.hh>
#include <gz/rendering/Image.hh>
#include <gz/sim/rendering/Events.hh>
#include <gz/sim/EventManager.hh>
#include <gz/msgs/stringmsg.pb.h>
#include <gz/plugin/Register.hh>
#include <gz/sim/System.hh>
#include <gz/sim/Model.hh>
#include <gz/sim/Util.hh>
#include <gz/sim/components/Camera.hh>
#include <gz/sim/components/Model.hh>
#include <gz/sim/components/Name.hh>
#include <gz/transport/Node.hh>
#include <gz/msgs/boolean.pb.h>
#include <gz/msgs/pose_v.pb.h>
#include <gz/msgs/Utility.hh>

class DatasetSystem: public gz::sim::System,
                     public gz::sim::ISystemConfigure,
                     public gz::sim::ISystemPreUpdate,
                     public gz::sim::ISystemPostUpdate {
 public:
  void Configure(const gz::sim::Entity &, const std::shared_ptr<const sdf::Element> &sdf,
                 gz::sim::EntityComponentManager &, gz::sim::EventManager &events) override {
    scenario = sdf->Get<int>("scenario");
    duration = sdf->Get<double>("duration");
    speed = sdf->Get<double>("speed");
    if (sdf->HasElement("lane_separation_m")) {
      laneSeparation = sdf->Get<double>("lane_separation_m");
    }
    pub = node.Advertise<gz::msgs::Pose_V>("/dataset/truth");
    timingPub = node.Advertise<gz::msgs::StringMsg>("/dataset/camera_timing");
    renderConnection = events.Connect<gz::sim::events::PreRender>([this]() {
      renderBegin = Monotonic();
    });
    postConnection = events.Connect<gz::sim::events::PostRender>([this]() {
      const double renderEnd = Monotonic();
      auto scene = gz::rendering::sceneFromFirstRenderEngine();
      if (!scene) return;
      for (unsigned int i=0; i<scene->SensorCount(); ++i) {
        auto camera = std::dynamic_pointer_cast<gz::rendering::Camera>(scene->SensorByIndex(i));
        if (!camera || camera->Name().find("dataset_uav") == std::string::npos) continue;
        // Ogre1 exposes no new-image callback. Read the existing render buffer
        // without advancing or rendering the scene. Match its bytes and scene
        // time to the independently received image; never call this exposure
        // duration or pretend PostRender is an exact publication timestamp.
        auto pixels = camera->CreateImage();
        camera->Copy(pixels);
        const auto sceneNs = std::chrono::duration_cast<std::chrono::nanoseconds>(scene->Time()).count();
        const auto checksum = crc32(0, pixels.Data<unsigned char>(), camera->ImageMemorySize());
        std::ostringstream out;
        out << std::setprecision(17) << "{\"scene_sim_ns\":" << sceneNs
            << ",\"render_begin_monotonic_s\":" << renderBegin
            << ",\"render_end_monotonic_s\":" << renderEnd
            << ",\"probe_end_monotonic_s\":" << Monotonic()
            << ",\"pixel_crc32\":" << checksum
            << ",\"width\":" << camera->ImageWidth() << ",\"height\":" << camera->ImageHeight() << "}";
        gz::msgs::StringMsg msg; msg.set_data(out.str()); timingPub.Publish(msg);
        break;
      }
    });
    node.Advertise("/dataset/start", &DatasetSystem::Start, this);
  }
  bool Start(const gz::msgs::Boolean &req, gz::msgs::Boolean &rep) {
    requested.store(req.data()); rep.set_data(true); return true;
  }
  void PreUpdate(const gz::sim::UpdateInfo &info, gz::sim::EntityComponentManager &ecm) override {
    if (info.paused) return;
    double now = std::chrono::duration<double>(info.simTime).count();
    if (requested.load() && start < 0) start = now + 2.0;
    double t = start < 0 ? 0 : std::clamp(now-start,0.0,duration);
    ecm.Each<gz::sim::components::Model, gz::sim::components::Name>(
      [&](const gz::sim::Entity &id, const auto *, const auto *name) {
        if (name->Data().rfind("car_",0) != 0) return true;
        double x=0, y=0, yaw=0;
        if (scenario == 4) { x = speed*(t-duration/2); }
        if (scenario == 5) {
          double a = 0.035*t + 0.0015*t*t;
          x=14*std::sin(a); y=14*(1-std::cos(a)); yaw=a;
        }
        if (scenario == 6) {
          bool second = name->Data() == "car_02";
          x = (second ? -1 : 1) * (t-duration/2)*0.65;
          y = (second ? 1 : -1) * laneSeparation / 2;
          yaw = second ? M_PI : 0;
        }
        gz::sim::Model(id).SetWorldPoseCmd(ecm, gz::math::Pose3d(x,y,0,0,0,yaw));
        return true;
      });
  }
  void PostUpdate(const gz::sim::UpdateInfo &info, const gz::sim::EntityComponentManager &ecm) override {
    if (info.paused) return;
    double now = std::chrono::duration<double>(info.simTime).count();
    if (now >= last && now-last < 0.0199) return;
    last=now;
    gz::msgs::Pose_V message;
    auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(info.simTime).count();
    message.mutable_header()->mutable_stamp()->set_sec(ns/1000000000);
    message.mutable_header()->mutable_stamp()->set_nsec(ns%1000000000);
    if (start >= 0) {
      auto data=message.mutable_header()->add_data();
      data->set_key("motion_start_sim_s"); data->add_value(std::to_string(start));
    }
    auto add=[&](gz::sim::Entity id, const std::string &name) {
      auto pose=message.add_pose(); gz::msgs::Set(pose, gz::sim::worldPose(id,ecm));
      pose->set_id(id); pose->set_name(name);
    };
    ecm.Each<gz::sim::components::Model,gz::sim::components::Name>(
      [&](const gz::sim::Entity &id,const auto *,const auto *name) {
        if (name->Data().rfind("car_",0)==0 || name->Data()=="dataset_uav") add(id,name->Data());
        return true;
      });
    ecm.Each<gz::sim::components::Camera>([&](const gz::sim::Entity &id,const auto *) {
      add(id,"camera/"+gz::sim::scopedName(id,ecm)); return true;
    });
    pub.Publish(message);
  }
 private:
  static double Monotonic() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  }
  gz::common::ConnectionPtr renderConnection, postConnection;
  gz::transport::Node::Publisher timingPub;
  double renderBegin=0;
  gz::transport::Node node;
  gz::transport::Node::Publisher pub;
  std::atomic<bool> requested{false};
  int scenario=1;
  double duration=30, speed=3, start=-1, last=-1;
  double laneSeparation = 2.1;
};
GZ_ADD_PLUGIN(DatasetSystem,gz::sim::System,gz::sim::ISystemConfigure,
              gz::sim::ISystemPreUpdate,gz::sim::ISystemPostUpdate)
GZ_ADD_PLUGIN_ALIAS(DatasetSystem,"DatasetSystem")
