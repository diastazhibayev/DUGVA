// Physical magnetic sensor, legacy PX4 GZBridge wire-format compatibility.
// This is a simulation sensor: physics pose rotates a geographic WMM field.
// It never reads estimated PX4 attitude, camera/vehicle targets or scoring data.
#include <chrono>
#include <random>
#include <gz/plugin/Register.hh>
#include <gz/sim/System.hh>
#include <gz/sim/Util.hh>
#include <gz/sim/components/Magnetometer.hh>
#include <gz/transport/Node.hh>
#include <gz/msgs/magnetometer.pb.h>

class PhysicalMagnetometerSystem : public gz::sim::System,
    public gz::sim::ISystemConfigure, public gz::sim::ISystemPostUpdate {
 public:
  void Configure(const gz::sim::Entity &, const std::shared_ptr<const sdf::Element> &sdf,
      gz::sim::EntityComponentManager &, gz::sim::EventManager &) override {
    field = sdf->Get<gz::math::Vector3d>("field_enu_tesla");
    generator.seed(sdf->Get<unsigned int>("seed"));
    pub = node.Advertise<gz::msgs::Magnetometer>(sdf->Get<std::string>("topic"));
  }
  void PostUpdate(const gz::sim::UpdateInfo &info,
      const gz::sim::EntityComponentManager &ecm) override {
    if (info.paused) return;
    double now = std::chrono::duration<double>(info.simTime).count();
    if (last >= 0 && now-last < 0.0099) return;
    last = now;
    ecm.Each<gz::sim::components::Magnetometer>([&](const gz::sim::Entity &id, const auto *) {
      if (gz::sim::scopedName(id,ecm).find("dataset_uav") == std::string::npos) return true;
      // World ENU -> sensor FLU; PX4 sensor is fixed with zero mounting rotation.
      auto flu = gz::sim::worldPose(id,ecm).Rot().Inverse().RotateVector(field)*1e4;
      double x=flu.X()+noise(generator), y=-flu.Y()+noise(generator), z=-flu.Z()+noise(generator);
      gz::msgs::Magnetometer msg;
      auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(info.simTime).count();
      msg.mutable_header()->mutable_stamp()->set_sec(ns/1000000000);
      msg.mutable_header()->mutable_stamp()->set_nsec(ns%1000000000);
      // Inverse of installed bridge [-wire_y,-wire_x,wire_z]. Wire values
      // intentionally retain gauss despite the historical field_tesla name.
      msg.mutable_field_tesla()->set_x(-y);
      msg.mutable_field_tesla()->set_y(-x);
      msg.mutable_field_tesla()->set_z(z);
      pub.Publish(msg);
      return false;
    });
  }
 private:
  gz::math::Vector3d field;
  gz::transport::Node node;
  gz::transport::Node::Publisher pub;
  std::mt19937 generator;
  std::normal_distribution<double> noise{0.0,0.0001}; // Gauss, matches legacy effective noise.
  double last=-1;
};
GZ_ADD_PLUGIN(PhysicalMagnetometerSystem,gz::sim::System,
             gz::sim::ISystemConfigure,gz::sim::ISystemPostUpdate)
GZ_ADD_PLUGIN_ALIAS(PhysicalMagnetometerSystem,"PhysicalMagnetometerSystem")
