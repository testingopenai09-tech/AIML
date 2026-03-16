//
//  AppDelegate.swift
//  ProjectLeoPoc001
//
//  Created by Prasad on 11/03/26.
//

import UIKit
import Photos

@main
class AppDelegate: UIResponder, UIApplicationDelegate {



    func application(_ application: UIApplication, didFinishLaunchingWithOptions launchOptions: [UIApplication.LaunchOptionsKey: Any]?) -> Bool {
        // Pre-warm Photos.framework + PhotosUI.framework on a background thread.
        // PHPickerViewController / UIImagePickerController load these frameworks
        // lazily on first use, blocking the main thread for 200-500 ms.
        // Touching PHPhotoLibrary here forces the dynamic load before any user tap.
        DispatchQueue.global(qos: .utility).async {
            _ = PHPhotoLibrary.authorizationStatus(for: .readWrite)
        }
        return true
    }

    // MARK: UISceneSession Lifecycle

    func application(_ application: UIApplication, configurationForConnecting connectingSceneSession: UISceneSession, options: UIScene.ConnectionOptions) -> UISceneConfiguration {
        // Called when a new scene session is being created.
        // Use this method to select a configuration to create the new scene with.
        return UISceneConfiguration(name: "Default Configuration", sessionRole: connectingSceneSession.role)
    }

    func application(_ application: UIApplication, didDiscardSceneSessions sceneSessions: Set<UISceneSession>) {
        // Called when the user discards a scene session.
        // If any sessions were discarded while the application was not running, this will be called shortly after application:didFinishLaunchingWithOptions.
        // Use this method to release any resources that were specific to the discarded scenes, as they will not return.
    }


}

